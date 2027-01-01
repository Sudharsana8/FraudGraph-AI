import io
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import MappingProxyType

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.adapters import (
    AdapterError,
    DatasetAdapter,
    SourceConnector,
    SourcePayload,
    adapt_source,
)
from src.datasets.snapshot import DatasetSnapshot

VALID_SHA256 = "0123456789abcdef" * 4


def make_snapshot() -> DatasetSnapshot:
    return DatasetSnapshot(
        tables={"data": pd.DataFrame({"amount": ["10", "20"]})},
        primary_table="data",
        source_metadata={"source_name": "sample.csv"},
        sha256=VALID_SHA256,
        sampling_metadata={
            "data": {
                "sampled": False,
                "source_rows": 2,
                "loaded_rows": 2,
            }
        },
    )


class FakeConnector:
    connector_type = "memory"

    def __init__(self, payload: SourcePayload) -> None:
        self._payload = payload

    def connect(self) -> SourcePayload:
        return self._payload


class FakeAdapter:
    adapter_name = "fake_csv"
    supported_formats = ("csv",)

    def __init__(self, result=None) -> None:
        self.received_payload: SourcePayload | None = None
        self._result = make_snapshot() if result is None else result

    def to_snapshot(self, payload: SourcePayload) -> DatasetSnapshot:
        self.received_payload = payload
        return self._result


class TestSourcePayload(unittest.TestCase):
    def test_valid_payload_normalizes_format_and_copies_metadata(self):
        original_metadata = {"delimiter": ","}
        stream = io.BytesIO(b"a,b\n1,2\n")

        payload = SourcePayload(
            handle=stream,
            format_name="  CSV ",
            connector_type=" stream ",
            source_name=" upload.csv ",
            metadata=original_metadata,
        )
        original_metadata["delimiter"] = ";"

        self.assertIs(payload.handle, stream)
        self.assertEqual(payload.format_name, "csv")
        self.assertEqual(payload.connector_type, "stream")
        self.assertEqual(payload.source_name, "upload.csv")
        self.assertEqual(payload.metadata, {"delimiter": ","})

    def test_default_optional_fields(self):
        payload = SourcePayload(
            handle=b"a\n1\n",
            format_name="csv",
            connector_type="bytes",
        )

        self.assertIsNone(payload.source_name)
        self.assertEqual(payload.metadata, {})

    def test_metadata_is_copied_and_read_only(self):
        original_metadata = {"delimiter": ","}
        payload = SourcePayload(
            handle=b"a,b\n1,2\n",
            format_name="csv",
            connector_type="bytes",
            metadata=original_metadata,
        )
        original_metadata["delimiter"] = ";"
        original_metadata["extra"] = "ignored"

        self.assertIsInstance(payload.metadata, MappingProxyType)
        self.assertEqual(payload.metadata, {"delimiter": ","})

        with self.assertRaises(TypeError):
            payload.metadata["delimiter"] = "\t"
        with self.assertRaises(TypeError):
            payload.metadata["new_key"] = "value"
        with self.assertRaises(TypeError):
            del payload.metadata["delimiter"]

    def test_metadata_accepts_read_only_mapping(self):
        source_metadata = MappingProxyType({"encoding": "utf-8"})
        payload = SourcePayload(
            handle=b"a\n1\n",
            format_name="csv",
            connector_type="bytes",
            metadata=source_metadata,
        )

        self.assertIsInstance(payload.metadata, MappingProxyType)
        self.assertEqual(payload.metadata, {"encoding": "utf-8"})

    def test_payload_is_frozen(self):
        payload = SourcePayload(
            handle=b"a\n1\n",
            format_name="csv",
            connector_type="bytes",
        )

        with self.assertRaises(FrozenInstanceError):
            payload.format_name = "json"
        with self.assertRaises(FrozenInstanceError):
            payload.metadata = {}

    def test_none_handle_rejected(self):
        with self.assertRaisesRegex(AdapterError, "handle"):
            SourcePayload(
                handle=None,
                format_name="csv",
                connector_type="bytes",
            )

    def test_invalid_format_name_and_connector_type_rejected(self):
        for bad_value in ("", "   ", None, 123):
            with self.subTest(field="format_name", value=bad_value):
                with self.assertRaisesRegex(AdapterError, "format_name"):
                    SourcePayload(
                        handle=b"a\n1\n",
                        format_name=bad_value,
                        connector_type="bytes",
                    )
            with self.subTest(field="connector_type", value=bad_value):
                with self.assertRaisesRegex(AdapterError, "connector_type"):
                    SourcePayload(
                        handle=b"a\n1\n",
                        format_name="csv",
                        connector_type=bad_value,
                    )

    def test_invalid_source_name_rejected(self):
        for bad_name in ("", "   ", 123):
            with self.subTest(source_name=bad_name):
                with self.assertRaisesRegex(AdapterError, "source_name"):
                    SourcePayload(
                        handle=b"a\n1\n",
                        format_name="csv",
                        connector_type="bytes",
                        source_name=bad_name,
                    )

    def test_invalid_metadata_rejected(self):
        for bad_metadata in (None, [("k", "v")], "bad", {"": "v"}, {1: "v"}):
            with self.subTest(metadata=bad_metadata):
                with self.assertRaisesRegex(AdapterError, "metadata"):
                    SourcePayload(
                        handle=b"a\n1\n",
                        format_name="csv",
                        connector_type="bytes",
                        metadata=bad_metadata,
                    )


class TestProtocols(unittest.TestCase):
    def test_structural_conformance(self):
        payload = SourcePayload(
            handle=b"a\n1\n",
            format_name="csv",
            connector_type="memory",
        )
        connector = FakeConnector(payload)
        adapter = FakeAdapter()

        self.assertIsInstance(connector, SourceConnector)
        self.assertIsInstance(adapter, DatasetAdapter)
        self.assertNotIsInstance(object(), SourceConnector)
        self.assertNotIsInstance(object(), DatasetAdapter)


class TestAdaptSource(unittest.TestCase):
    def setUp(self):
        self.payload = SourcePayload(
            handle=b"amount\n10\n",
            format_name="csv",
            connector_type="memory",
            source_name="sample.csv",
        )

    def test_resolves_adapter_and_returns_snapshot(self):
        expected = make_snapshot()
        adapter = FakeAdapter(result=expected)

        snapshot = adapt_source(self.payload, {"csv": adapter})

        self.assertIs(snapshot, expected)
        self.assertIs(adapter.received_payload, self.payload)

    def test_case_insensitive_supported_format_match(self):
        class UpperFormatAdapter(FakeAdapter):
            supported_formats = ("CSV",)

        expected = make_snapshot()
        adapter = UpperFormatAdapter(result=expected)

        snapshot = adapt_source(self.payload, {"csv": adapter})

        self.assertIs(snapshot, expected)

    def test_rejects_invalid_payload_or_adapters_mapping(self):
        with self.assertRaisesRegex(TypeError, "SourcePayload"):
            adapt_source("not-a-payload", {"csv": FakeAdapter()})

        with self.assertRaisesRegex(TypeError, "mapping"):
            adapt_source(self.payload, [("csv", FakeAdapter())])

    def test_rejects_unregistered_format(self):
        with self.assertRaisesRegex(AdapterError, "Unsupported source format"):
            adapt_source(self.payload, {})

        with self.assertRaisesRegex(AdapterError, "json"):
            adapt_source(self.payload, {"json": FakeAdapter()})

    def test_rejects_object_not_implementing_adapter_protocol(self):
        with self.assertRaisesRegex(AdapterError, "DatasetAdapter protocol"):
            adapt_source(self.payload, {"csv": object()})

    def test_rejects_invalid_or_mismatched_supported_formats(self):
        class StringFormatsAdapter(FakeAdapter):
            supported_formats = "csv"

        class EmptyFormatsAdapter(FakeAdapter):
            supported_formats = ()

        class BlankFormatEntryAdapter(FakeAdapter):
            supported_formats = ("   ",)

        class OtherFormatAdapter(FakeAdapter):
            supported_formats = ("json",)

        cases = [
            ("bare_string", StringFormatsAdapter(), "tuple, list, set, or frozenset"),
            ("empty", EmptyFormatsAdapter(), "at least one supported format"),
            ("blank_entry", BlankFormatEntryAdapter(), "supported_formats entry"),
            ("mismatch", OtherFormatAdapter(), "does not support format"),
        ]
        for label, adapter, pattern in cases:
            with self.subTest(case=label):
                with self.assertRaisesRegex(AdapterError, pattern):
                    adapt_source(self.payload, {"csv": adapter})

    def test_rejects_adapter_returning_non_snapshot(self):
        adapter = FakeAdapter(result={"not": "a snapshot"})

        with self.assertRaisesRegex(AdapterError, "DatasetSnapshot"):
            adapt_source(self.payload, {"csv": adapter})


if __name__ == "__main__":
    unittest.main()
