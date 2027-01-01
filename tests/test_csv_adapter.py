import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest import mock

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.adapters import (
    AdapterError,
    DatasetAdapter,
    SourcePayload,
    adapt_source,
)
from src.datasets.connectors import (
    BinaryStreamConnector,
    BytesConnector,
    LocalFileConnector,
)
from src.datasets.csv_adapter import CsvDatasetAdapter
from src.datasets.csv_loader import (
    CSV_TABLE_NAME,
    CsvLoadError,
    CsvResourceLimitError,
    load_csv,
)
from src.datasets.profiler import profile_snapshot


class NonSeekableBinaryStream:
    def __init__(self, payload: bytes) -> None:
        self._buffer = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._buffer.read(size)


class TestCsvDatasetAdapter(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self.temp_dir = Path(self._temp_dir.name)
        self.raw_csv = b"id,amount,label\n001,10.5,fraud\n002,20,legit\n"
        self.csv_file = self.temp_dir / "sample.csv"
        self.csv_file.write_bytes(self.raw_csv)

    def test_conforms_to_dataset_adapter_protocol(self):
        adapter = CsvDatasetAdapter()

        self.assertIsInstance(adapter, DatasetAdapter)
        self.assertEqual(adapter.adapter_name, "csv")
        self.assertEqual(adapter.supported_formats, ("csv",))

    def test_local_file_connector_matches_load_csv_and_profiles_cleanly(self):
        expected = load_csv(self.csv_file)
        payload = LocalFileConnector(self.csv_file).connect()
        adapter = CsvDatasetAdapter()

        snapshot = adapter.to_snapshot(payload)

        self.assertEqual(snapshot.primary_table, expected.primary_table)
        self.assertEqual(set(snapshot.tables), {CSV_TABLE_NAME})
        pd.testing.assert_frame_equal(
            snapshot.tables[CSV_TABLE_NAME], expected.tables[CSV_TABLE_NAME]
        )
        self.assertEqual(snapshot.sha256, expected.sha256)
        self.assertEqual(snapshot.sampling_metadata, expected.sampling_metadata)
        self.assertEqual(
            snapshot.source_metadata,
            {
                **expected.source_metadata,
                "adapter_name": "csv",
                "connector_type": "local_file",
            },
        )
        self.assertNotIn(str(self.temp_dir), str(snapshot.source_metadata))

        with mock.patch("builtins.open", side_effect=AssertionError("open called")):
            profile = profile_snapshot(snapshot)

        json.dumps(profile, allow_nan=False)
        self.assertEqual(profile["sha256"], expected.sha256)
        self.assertEqual(profile["source_metadata"]["adapter_name"], "csv")
        self.assertEqual(
            profile["source_metadata"]["connector_type"], "local_file"
        )
        self.assertEqual(
            profile["tables"][CSV_TABLE_NAME]["statistics_scope"], "full_source"
        )

    def test_bytes_connector_supports_bytes_bytearray_and_memoryview(self):
        adapter = CsvDatasetAdapter()
        cases = [
            ("bytes", self.raw_csv),
            ("bytearray", bytearray(self.raw_csv)),
            ("memoryview", memoryview(self.raw_csv)),
        ]

        for label, data in cases:
            with self.subTest(kind=label):
                payload = BytesConnector(data, source_name="mem.csv").connect()
                snapshot = adapter.to_snapshot(payload)

                self.assertEqual(snapshot.primary_table, CSV_TABLE_NAME)
                self.assertEqual(snapshot.source_metadata["source_name"], "mem.csv")
                self.assertEqual(snapshot.source_metadata["adapter_name"], "csv")
                self.assertEqual(snapshot.source_metadata["connector_type"], "bytes")
                self.assertEqual(
                    snapshot.tables[CSV_TABLE_NAME].values.tolist(),
                    [["001", "10.5", "fraud"], ["002", "20", "legit"]],
                )

    def test_binary_stream_connector_leaves_caller_stream_open(self):
        seekable = io.BytesIO(self.raw_csv)
        seekable.name = r"C:\private\dir\upload.csv"
        payload = BinaryStreamConnector(seekable).connect()

        snapshot = CsvDatasetAdapter().to_snapshot(payload)

        self.assertFalse(seekable.closed)
        self.assertEqual(snapshot.source_metadata["source_name"], "upload.csv")
        self.assertEqual(snapshot.source_metadata["connector_type"], "binary_stream")
        self.assertEqual(snapshot.source_metadata["adapter_name"], "csv")

        non_seekable = NonSeekableBinaryStream(self.raw_csv)
        stream_payload = BinaryStreamConnector(
            non_seekable, source_name="stream.csv"
        ).connect()
        stream_snapshot = CsvDatasetAdapter().to_snapshot(stream_payload)
        self.assertEqual(
            stream_snapshot.source_metadata["source_name"], "stream.csv"
        )
        self.assertEqual(stream_snapshot.sha256, snapshot.sha256)

    def test_works_with_adapt_source_resolver(self):
        payload = LocalFileConnector(self.csv_file).connect()
        adapters = {"csv": CsvDatasetAdapter()}

        snapshot = adapt_source(payload, adapters)

        self.assertEqual(snapshot.primary_table, CSV_TABLE_NAME)
        self.assertEqual(snapshot.source_metadata["adapter_name"], "csv")
        self.assertEqual(snapshot.source_metadata["connector_type"], "local_file")

    def test_does_not_mutate_or_let_payload_metadata_override_m1_keys(self):
        conflicting_metadata = {
            "format": "json",
            "source_name": "spoofed.json",
            "size_bytes": 999999,
            "encoding": "latin-1",
            "delimiter": ";",
            "adapter_name": "spoofed_adapter",
            "connector_type": "spoofed_connector",
            "note": "untrusted",
        }
        payload = BytesConnector(
            self.raw_csv,
            source_name="safe.csv",
            metadata=conflicting_metadata,
        ).connect()
        before = dict(payload.metadata)

        snapshot = CsvDatasetAdapter().to_snapshot(payload)

        self.assertIsInstance(payload.metadata, MappingProxyType)
        self.assertEqual(dict(payload.metadata), before)
        self.assertEqual(
            snapshot.source_metadata,
            {
                "format": "csv",
                "source_name": "safe.csv",
                "size_bytes": len(self.raw_csv),
                "encoding": "utf-8-sig",
                "delimiter": ",",
                "adapter_name": "csv",
                "connector_type": "bytes",
            },
        )
        self.assertNotIn("note", snapshot.source_metadata)

    def test_forwards_options_and_preserves_sampling_metadata(self):
        raw = (
            "id;value\n"
            + "".join(f"{index};caf\u00e9_{index}\n" for index in range(10))
        ).encode("cp1252")
        expected = load_csv(
            io.BytesIO(raw),
            source_name="opts.csv",
            encoding="cp1252",
            delimiter=";",
            max_rows=4,
            seed=42,
        )
        payload = BytesConnector(raw, source_name="opts.csv").connect()
        adapter = CsvDatasetAdapter(
            encoding="cp1252",
            delimiter=";",
            max_rows=4,
            seed=42,
        )

        snapshot = adapter.to_snapshot(payload)

        pd.testing.assert_frame_equal(
            snapshot.tables[CSV_TABLE_NAME], expected.tables[CSV_TABLE_NAME]
        )
        self.assertEqual(snapshot.sha256, expected.sha256)
        self.assertEqual(snapshot.sampling_metadata, expected.sampling_metadata)
        self.assertTrue(snapshot.sampling_metadata[CSV_TABLE_NAME]["sampled"])
        self.assertEqual(snapshot.source_metadata["encoding"], "cp1252")
        self.assertEqual(snapshot.source_metadata["delimiter"], ";")

    def test_rejects_unsupported_format_with_adapter_error(self):
        adapter = CsvDatasetAdapter()
        payload = SourcePayload(
            handle=b'{"a": 1}',
            format_name="json",
            connector_type="bytes",
            source_name="data.json",
        )

        with self.assertRaisesRegex(AdapterError, "only supports formats"):
            adapter.to_snapshot(payload)

    def test_rejects_non_source_payload(self):
        adapter = CsvDatasetAdapter()

        with self.assertRaisesRegex(TypeError, "SourcePayload"):
            adapter.to_snapshot(self.raw_csv)

    def test_propagates_csv_loader_errors(self):
        malformed = BytesConnector(b"a,b\n1,2,3\n", source_name="bad.csv").connect()
        with self.assertRaises(CsvLoadError):
            CsvDatasetAdapter().to_snapshot(malformed)

        too_wide = BytesConnector(b"a,b,c\n1,2,3\n", source_name="wide.csv").connect()
        with self.assertRaises(CsvResourceLimitError):
            CsvDatasetAdapter(max_columns=2).to_snapshot(too_wide)

    def test_enforces_file_cell_and_field_size_resource_limits(self):
        payload = BytesConnector(
            b"a,b\n12345,x\n67890,y\n", source_name="limits.csv"
        ).connect()

        with self.assertRaisesRegex(CsvResourceLimitError, "max_file_bytes"):
            CsvDatasetAdapter(max_file_bytes=4).to_snapshot(payload)

        with self.assertRaisesRegex(CsvResourceLimitError, "max_cells"):
            CsvDatasetAdapter(max_cells=3).to_snapshot(payload)

        with self.assertRaisesRegex(CsvResourceLimitError, "max_field_size"):
            CsvDatasetAdapter(max_field_size=4).to_snapshot(payload)

    def test_stream_closed_after_connect_fails_in_adapter(self):
        stream = io.BytesIO(self.raw_csv)
        payload = BinaryStreamConnector(stream, source_name="closed.csv").connect()
        stream.close()

        with self.assertRaises(CsvLoadError):
            CsvDatasetAdapter().to_snapshot(payload)


if __name__ == "__main__":
    unittest.main()
