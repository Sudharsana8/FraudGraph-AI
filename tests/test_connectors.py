import errno
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.adapters import AdapterError, SourceConnector, SourcePayload
from src.datasets.connectors import (
    DEFAULT_FORMAT_NAME,
    BinaryStreamConnector,
    BytesConnector,
    LocalFileConnector,
)


class NonSeekableBinaryStream:
    def __init__(self, payload: bytes) -> None:
        self._buffer = io.BytesIO(payload)
        self.read_called = False

    def read(self, size: int = -1) -> bytes:
        self.read_called = True
        return self._buffer.read(size)


class TestLocalFileConnector(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self.temp_dir = Path(self._temp_dir.name)
        self.sample_file = self.temp_dir / "transactions.csv"
        self.sample_file.write_bytes(b"id,amount\n1,10.5\n")

    def test_valid_local_file_returns_payload_without_reading(self):
        connector = LocalFileConnector(self.sample_file)
        self.assertIsInstance(connector, SourceConnector)

        with mock.patch("builtins.open", side_effect=AssertionError("open called")):
            with mock.patch.object(
                Path, "open", side_effect=AssertionError("Path.open called")
            ):
                payload = connector.connect()

        self.assertIsInstance(payload, SourcePayload)
        self.assertEqual(payload.handle, self.sample_file)
        self.assertIsInstance(payload.handle, Path)
        self.assertEqual(payload.format_name, DEFAULT_FORMAT_NAME)
        self.assertEqual(payload.connector_type, "local_file")
        self.assertEqual(payload.source_name, "transactions.csv")
        self.assertIsInstance(payload.metadata, MappingProxyType)
        self.assertEqual(payload.metadata, {})
        self.assertNotIn(str(self.temp_dir), payload.source_name)
        self.assertNotIn(str(self.temp_dir), str(dict(payload.metadata)))

    def test_accepts_string_path_and_sanitizes_explicit_source_name(self):
        original_metadata = {"delimiter": ","}
        connector = LocalFileConnector(
            str(self.sample_file),
            format_name=" CSV ",
            source_name=r"C:\private\folder\export.csv",
            metadata=original_metadata,
        )
        original_metadata["delimiter"] = ";"

        payload = connector.connect()

        self.assertEqual(payload.handle, self.sample_file)
        self.assertEqual(payload.format_name, "csv")
        self.assertEqual(payload.source_name, "export.csv")
        self.assertEqual(payload.metadata, {"delimiter": ","})

    def test_missing_path_and_directory_rejected_without_exposing_full_path(self):
        missing = self.temp_dir / "missing.csv"
        with self.assertRaises(AdapterError) as missing_ctx:
            LocalFileConnector(missing).connect()
        self.assertIn("missing.csv", str(missing_ctx.exception))
        self.assertNotIn(str(self.temp_dir), str(missing_ctx.exception))

        with self.assertRaises(AdapterError) as dir_ctx:
            LocalFileConnector(self.temp_dir).connect()
        self.assertIn(self.temp_dir.name, str(dir_ctx.exception))
        self.assertNotIn(str(self.temp_dir), str(dir_ctx.exception))

    def test_os_error_sanitizes_full_path(self):
        error = PermissionError(
            errno.EACCES, "Permission denied", str(self.sample_file)
        )
        connector = LocalFileConnector(self.sample_file)

        with mock.patch.object(Path, "exists", side_effect=error):
            with self.assertRaises(AdapterError) as ctx:
                connector.connect()

        message = str(ctx.exception)
        self.assertIn("transactions.csv", message)
        self.assertIn("Permission denied", message)
        self.assertNotIn(str(self.temp_dir), message)

    def test_invalid_path_arguments_rejected(self):
        for bad_path in ("", "   ", None, 123, b"file.csv"):
            with self.subTest(path=bad_path):
                with self.assertRaisesRegex(AdapterError, "path"):
                    LocalFileConnector(bad_path)


class TestBytesConnector(unittest.TestCase):
    def test_bytes_bytearray_and_memoryview_preserve_handle_identity(self):
        raw = b"id,amount\n1,20\n"
        cases = [
            ("bytes", raw),
            ("bytearray", bytearray(raw)),
            ("memoryview", memoryview(raw)),
        ]

        for label, data in cases:
            with self.subTest(kind=label):
                connector = BytesConnector(data)
                self.assertIsInstance(connector, SourceConnector)

                payload = connector.connect()

                self.assertIsInstance(payload, SourcePayload)
                self.assertIs(payload.handle, data)
                self.assertEqual(payload.format_name, DEFAULT_FORMAT_NAME)
                self.assertEqual(payload.connector_type, "bytes")
                self.assertEqual(payload.source_name, "<memory>")
                self.assertIsInstance(payload.metadata, MappingProxyType)
                self.assertEqual(payload.metadata, {})

    def test_sanitizes_source_name_and_copies_metadata(self):
        raw = b"a\n1\n"
        metadata = {"encoding": "utf-8"}
        connector = BytesConnector(
            raw,
            format_name="CSV",
            source_name="/var/private/upload.csv",
            metadata=metadata,
        )
        metadata["encoding"] = "latin-1"

        payload = connector.connect()

        self.assertIs(payload.handle, raw)
        self.assertEqual(payload.format_name, "csv")
        self.assertEqual(payload.source_name, "upload.csv")
        self.assertEqual(payload.metadata, {"encoding": "utf-8"})

    def test_invalid_bytes_like_inputs_rejected(self):
        for invalid in ("text", None, 123, [1, 2], io.BytesIO(b"a\n1\n")):
            with self.subTest(value=type(invalid).__name__):
                with self.assertRaisesRegex(AdapterError, "bytes"):
                    BytesConnector(invalid)


class TestBinaryStreamConnector(unittest.TestCase):
    def test_preserves_handle_position_and_open_state_without_reading(self):
        stream = io.BytesIO(b"header\n1,2\n3,4\n")
        stream.seek(7)
        connector = BinaryStreamConnector(stream)
        self.assertIsInstance(connector, SourceConnector)

        payload = connector.connect()

        self.assertIsInstance(payload, SourcePayload)
        self.assertIs(payload.handle, stream)
        self.assertFalse(stream.closed)
        self.assertEqual(stream.tell(), 7)
        self.assertEqual(payload.format_name, DEFAULT_FORMAT_NAME)
        self.assertEqual(payload.connector_type, "binary_stream")
        self.assertEqual(payload.source_name, "<stream>")
        self.assertIsInstance(payload.metadata, MappingProxyType)
        self.assertEqual(payload.metadata, {})

    def test_does_not_read_non_seekable_stream_on_connect(self):
        stream = NonSeekableBinaryStream(b"a,b\n1,2\n")
        payload = BinaryStreamConnector(stream).connect()

        self.assertIs(payload.handle, stream)
        self.assertFalse(stream.read_called)
        self.assertEqual(payload.source_name, "<stream>")

    def test_sanitizes_stream_name_attribute_and_explicit_source_name(self):
        named_stream = io.BytesIO(b"a\n1\n")
        named_stream.name = r"C:\Users\alice\data.csv"
        payload = BinaryStreamConnector(named_stream).connect()
        self.assertEqual(payload.source_name, "data.csv")

        override_payload = BinaryStreamConnector(
            named_stream, source_name="/tmp/private/override.csv"
        ).connect()
        self.assertEqual(override_payload.source_name, "override.csv")

    def test_rejects_text_streams_and_invalid_objects(self):
        class NonReadable:
            pass

        class NonCallableRead:
            read = "not callable"

        for invalid in (
            io.StringIO("a,b\n1,2\n"),
            io.TextIOWrapper(io.BytesIO(b"a\n1\n"), encoding="utf-8"),
            b"a\n1\n",
            "a\n1\n",
            None,
            123,
            NonReadable(),
            NonCallableRead(),
        ):
            with self.subTest(value=type(invalid).__name__):
                with self.assertRaisesRegex(AdapterError, "binary readable stream"):
                    BinaryStreamConnector(invalid)

    def test_rejects_already_closed_stream(self):
        stream = io.BytesIO(b"a,b\n1,2\n")
        stream.close()

        with self.assertRaisesRegex(AdapterError, "closed"):
            BinaryStreamConnector(stream)

    def test_rejects_stream_closed_after_init(self):
        stream = io.BytesIO(b"a,b\n1,2\n")
        connector = BinaryStreamConnector(stream)
        stream.close()

        with self.assertRaisesRegex(AdapterError, "closed"):
            connector.connect()

    def test_duck_typed_stream_without_reliable_closed_flag_still_accepted(self):
        class NonBoolClosedStream:
            closed = "not-a-bool"

            def __init__(self) -> None:
                self.read_called = False

            def read(self, size: int = -1) -> bytes:
                self.read_called = True
                return b""

        no_closed = NonSeekableBinaryStream(b"a,b\n1,2\n")
        payload_a = BinaryStreamConnector(no_closed).connect()
        self.assertIs(payload_a.handle, no_closed)
        self.assertFalse(no_closed.read_called)

        non_bool_closed = NonBoolClosedStream()
        payload_b = BinaryStreamConnector(non_bool_closed).connect()
        self.assertIs(payload_b.handle, non_bool_closed)
        self.assertFalse(non_bool_closed.read_called)


if __name__ == "__main__":
    unittest.main()
