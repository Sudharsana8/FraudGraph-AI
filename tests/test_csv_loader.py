import csv
import errno
import hashlib
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.csv_loader import (
    CSV_TABLE_NAME,
    DEFAULT_LOCAL_MAX_FILE_BYTES,
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_COLUMNS,
    DEFAULT_MAX_FIELD_SIZE,
    DEFAULT_MAX_ROWS,
    DEFAULT_SEED,
    DEFAULT_STREAM_MAX_FILE_BYTES,
    CsvLoadError,
    CsvResourceLimitError,
    _source_display_name,
    _validate_source_name,
    load_csv,
)


class NonSeekableBinaryStream:
    def __init__(self, payload):
        self._buffer = io.BytesIO(payload)

    def read(self, size=-1):
        return self._buffer.read(size)


class DelayedBinaryStream(io.BytesIO):
    def __init__(self, payload, *, started_event=None, delay=0.0):
        super().__init__(payload)
        self._started_event = started_event
        self._delay = delay
        self._delayed = False

    def read(self, size=-1):
        if not self._delayed:
            self._delayed = True
            if self._started_event is not None:
                self._started_event.set()
            if self._delay:
                time.sleep(self._delay)
        return super().read(size)


class TestCsvLoader(unittest.TestCase):
    def setUp(self):
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary_directory.cleanup)
        self.temp_dir = Path(self._temporary_directory.name)

    def write_csv(self, name, content):
        path = self.temp_dir / name
        payload = content.encode("utf-8") if isinstance(content, str) else content
        path.write_bytes(payload)
        return path

    def test_default_constants_match_initial_limits(self):
        self.assertEqual(DEFAULT_LOCAL_MAX_FILE_BYTES, 300 * 1024 * 1024)
        self.assertEqual(DEFAULT_STREAM_MAX_FILE_BYTES, 50 * 1024 * 1024)
        self.assertEqual(DEFAULT_MAX_ROWS, 100_000)
        self.assertEqual(DEFAULT_MAX_COLUMNS, 500)
        self.assertEqual(DEFAULT_MAX_CELLS, 2_000_000)
        self.assertEqual(DEFAULT_MAX_FIELD_SIZE, 64 * 1024)
        self.assertEqual(DEFAULT_SEED, 42)

    def test_loads_local_utf8_bom_csv_as_strings(self):
        raw = (
            b"\xef\xbb\xbf"
            + "id,name,note,empty\r\n"
            "001, Alice ,caf\u00e9, \r\n"
            "2,Bob,,x\r\n".encode("utf-8")
        )
        path = self.write_csv("sample.csv", raw)

        snapshot = load_csv(path)

        self.assertEqual(snapshot.primary_table, CSV_TABLE_NAME)
        self.assertEqual(set(snapshot.tables), {CSV_TABLE_NAME})
        frame = snapshot.tables[CSV_TABLE_NAME]
        self.assertEqual(list(frame.columns), ["id", "name", "note", "empty"])
        self.assertEqual(
            frame.values.tolist(),
            [
                ["001", " Alice ", "caf\u00e9", " "],
                ["2", "Bob", "", "x"],
            ],
        )
        self.assertTrue(
            all(
                isinstance(value, str)
                for row in frame.itertuples(index=False, name=None)
                for value in row
            )
        )
        self.assertEqual(snapshot.sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(
            snapshot.source_metadata,
            {
                "format": "csv",
                "source_name": "sample.csv",
                "size_bytes": len(raw),
                "encoding": "utf-8-sig",
                "delimiter": ",",
            },
        )
        self.assertEqual(
            snapshot.sampling_metadata[CSV_TABLE_NAME],
            {
                "sampled": False,
                "source_rows": 2,
                "loaded_rows": 2,
                "strategy": "full",
                "seed": DEFAULT_SEED,
                "max_rows": DEFAULT_MAX_ROWS,
            },
        )

    def test_preserves_headers_without_stripping(self):
        raw = " leading ,other\r\nvalue,1\r\n"
        path = self.write_csv("headers.csv", raw)

        snapshot = load_csv(str(path))

        frame = snapshot.tables[CSV_TABLE_NAME]
        self.assertEqual(list(frame.columns), [" leading ", "other"])
        self.assertEqual(frame.values.tolist(), [["value", "1"]])

    def test_quoted_multiline_fields_and_missing_final_newline(self):
        raw = 'a,b\n"x,y","line1\nline2"\n"say ""hi""",z'
        path = self.write_csv("quoted.csv", raw)

        snapshot = load_csv(path)

        frame = snapshot.tables[CSV_TABLE_NAME]
        self.assertEqual(
            frame.values.tolist(),
            [["x,y", "line1\nline2"], ['say "hi"', "z"]],
        )
        self.assertEqual(snapshot.sha256, hashlib.sha256(raw.encode("utf-8")).hexdigest())

    def test_blank_duplicate_and_whitespace_colliding_headers_rejected(self):
        cases = {
            "blank": "a,,c\n1,2,3\n",
            "whitespace_blank": "a,   ,c\n1,2,3\n",
            "duplicate": "a,a\n1,2\n",
            "padded_collision": "a, a \n1,2\n",
            "internal_whitespace_collision": "a\tb,a b\n1,2\n",
        }
        for name, content in cases.items():
            with self.subTest(name=name):
                path = self.write_csv(f"{name}.csv", content)
                with self.assertRaises(CsvLoadError):
                    load_csv(path)

    def test_empty_and_header_only_sources_rejected(self):
        empty = self.write_csv("empty.csv", b"")
        header_only = self.write_csv("header_only.csv", "a,b\n")
        for path in (empty, header_only):
            with self.subTest(name=path.name):
                with self.assertRaises(CsvLoadError):
                    load_csv(path)

    def test_malformed_rows_and_blank_rows_rejected(self):
        cases = {
            "unclosed_quote": 'a,b\n"1,2\n',
            "bad_quote": 'a,b\n"x"y,z\n',
            "extra_field": "a,b\n1,2,3\n",
            "missing_field": "a,b\n1\n",
            "internal_blank": "a,b\n1,2\n\n3,4\n",
        }
        for name, content in cases.items():
            with self.subTest(name=name):
                path = self.write_csv(f"{name}.csv", content)
                with self.assertRaises(CsvLoadError):
                    load_csv(path)

    def test_raw_nul_bytes_rejected(self):
        path = self.write_csv("nul.csv", b"a,b\n1,\x00\n")

        with self.assertRaisesRegex(CsvLoadError, "NUL"):
            load_csv(path)

    def test_utf16_bom_source_supported(self):
        raw = "id,name\n1,caf\u00e9\n".encode("utf-16")
        path = self.write_csv("utf16.csv", raw)

        snapshot = load_csv(path, encoding="utf-16")

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].values.tolist(),
            [["1", "caf\u00e9"]],
        )
        self.assertEqual(snapshot.sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(snapshot.source_metadata["size_bytes"], len(raw))
        self.assertEqual(snapshot.source_metadata["encoding"], "utf-16")

    def test_utf16_endian_sources_supported(self):
        for encoding in ("utf-16-le", "utf-16-be"):
            with self.subTest(encoding=encoding):
                raw = "a,b\n1,2\n".encode(encoding)
                snapshot = load_csv(
                    io.BytesIO(raw),
                    source_name="utf16_endian.csv",
                    encoding=encoding,
                )

                self.assertEqual(
                    snapshot.tables[CSV_TABLE_NAME].values.tolist(),
                    [["1", "2"]],
                )
                self.assertEqual(
                    snapshot.sha256, hashlib.sha256(raw).hexdigest()
                )

    def test_utf16_decoded_nul_character_rejected(self):
        raw = "a,b\n1,\x00\n".encode("utf-16")
        path = self.write_csv("utf16_nul.csv", raw)

        with self.assertRaisesRegex(CsvLoadError, "NUL"):
            load_csv(path, encoding="utf-16")

    def test_invalid_encoding_rejected_without_cp1252_fallback(self):
        raw = "name\ncaf\u00e9\n".encode("cp1252")
        path = self.write_csv("cp1252.csv", raw)

        with self.assertRaises(CsvLoadError):
            load_csv(path)

        snapshot = load_csv(path, encoding="cp1252")
        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].values.tolist(), [["caf\u00e9"]]
        )
        self.assertEqual(snapshot.source_metadata["encoding"], "cp1252")
        self.assertEqual(snapshot.sha256, hashlib.sha256(raw).hexdigest())

    def test_invalid_encoding_name_rejected(self):
        path = self.write_csv("valid.csv", "a\n1\n")

        with self.assertRaises(CsvLoadError):
            load_csv(path, encoding="not-a-real-encoding")

    def test_invalid_encoding_late_in_file_rejected(self):
        path = self.write_csv("late_invalid.csv", b"a\nok\n\xff\n")

        with self.assertRaises(CsvLoadError):
            load_csv(path)

    def test_loads_caller_provided_binary_stream_without_closing_it(self):
        raw = b"a,b\n1,2\n"
        stream = io.BytesIO(raw)

        snapshot = load_csv(stream, source_name="upload.csv")

        self.assertFalse(stream.closed)
        self.assertEqual(snapshot.sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(snapshot.source_metadata["source_name"], "upload.csv")
        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].values.tolist(), [["1", "2"]]
        )

    def test_loads_non_seekable_binary_stream(self):
        raw = b"a,b\n1,2\n"

        snapshot = load_csv(
            NonSeekableBinaryStream(raw), source_name="stream.csv"
        )

        self.assertEqual(snapshot.source_metadata["source_name"], "stream.csv")
        self.assertEqual(snapshot.sha256, hashlib.sha256(raw).hexdigest())

    def test_loads_bytes_source(self):
        raw = b"a,b\n1,2\n"

        snapshot = load_csv(raw, source_name="bytes.csv")

        self.assertEqual(snapshot.source_metadata["source_name"], "bytes.csv")
        self.assertEqual(snapshot.source_metadata["size_bytes"], len(raw))
        self.assertEqual(snapshot.sha256, hashlib.sha256(raw).hexdigest())

    def test_text_stream_rejected(self):
        with self.assertRaises(CsvLoadError):
            load_csv(io.StringIO("a\n1\n"))

    def test_stream_returning_text_rejected(self):
        class TextReturningStream:
            def read(self, size=-1):
                return "a\n1\n"

        with self.assertRaises(CsvLoadError):
            load_csv(TextReturningStream())

    def test_missing_path_and_directory_rejected(self):
        with self.assertRaises(CsvLoadError):
            load_csv(self.temp_dir / "missing.csv")
        with self.assertRaises(CsvLoadError):
            load_csv(self.temp_dir)

    def test_path_errors_do_not_expose_full_local_paths(self):
        missing = self.temp_dir / "missing.csv"

        with self.assertRaises(CsvLoadError) as missing_ctx:
            load_csv(missing)
        missing_message = str(missing_ctx.exception)
        self.assertNotIn(str(self.temp_dir), missing_message)
        self.assertNotIn(str(missing), missing_message)
        self.assertIn(missing.name, missing_message)

        with self.assertRaises(CsvLoadError) as directory_ctx:
            load_csv(self.temp_dir)
        directory_message = str(directory_ctx.exception)
        self.assertNotIn(str(self.temp_dir), directory_message)
        self.assertIn(self.temp_dir.name, directory_message)

    def test_os_error_messages_do_not_expose_full_local_paths(self):
        path = self.write_csv("open_error.csv", "a\n1\n")
        open_error = PermissionError(
            errno.EACCES, "Permission denied", str(path)
        )

        with mock.patch.object(Path, "open", side_effect=open_error):
            with self.assertRaises(CsvLoadError) as open_ctx:
                load_csv(path)

        open_message = str(open_ctx.exception)
        self.assertNotIn(str(self.temp_dir), open_message)
        self.assertNotIn(str(path), open_message)
        self.assertIn("Permission denied", open_message)
        self.assertIn(path.name, open_message)

        class FailingReadStream:
            def __init__(self, filename):
                self._filename = filename

            def read(self, size=-1):
                raise OSError(
                    errno.EIO,
                    "Input/output error",
                    str(self._filename),
                )

        with self.assertRaises(CsvLoadError) as read_ctx:
            load_csv(
                FailingReadStream(self.temp_dir / "secret.csv"),
                source_name="upload.csv",
            )

        read_message = str(read_ctx.exception)
        self.assertNotIn(str(self.temp_dir), read_message)
        self.assertNotIn("secret.csv", read_message)
        self.assertIn("Input/output error", read_message)

    def test_stream_value_error_messages_do_not_expose_paths(self):
        secret_path = self.temp_dir / "private" / "secret.csv"
        failure = ValueError(f"Unable to read {secret_path}")

        class ValueErrorStream:
            def read(self, size=-1):
                raise failure

        with self.assertRaises(CsvLoadError) as ctx:
            load_csv(ValueErrorStream(), source_name="upload.csv")

        message = str(ctx.exception)
        self.assertNotIn(str(self.temp_dir), message)
        self.assertNotIn("secret.csv", message)
        self.assertIn("ValueError", message)
        self.assertIs(ctx.exception.__cause__, failure)

    def test_source_name_and_stream_names_use_cross_platform_leaves(self):
        raw = b"id,value\n1,alpha\n"
        cases = [
            (r"C:\Users\alice\transactions.csv", "transactions.csv"),
            ("C:/Users/alice/transactions.csv", "transactions.csv"),
            ("/private/var/data/transactions.csv", "transactions.csv"),
            (r"\\server\share\transactions.csv", "transactions.csv"),
            ("folder/transactions.csv/", "transactions.csv"),
        ]
        for supplied, expected in cases:
            with self.subTest(supplied=supplied):
                snapshot = load_csv(
                    io.BytesIO(raw), source_name=supplied
                )
                self.assertEqual(
                    snapshot.source_metadata["source_name"], expected
                )

        for supplied, expected in cases:
            with self.subTest(stream_name=supplied):
                stream = io.BytesIO(raw)
                stream.name = supplied
                snapshot = load_csv(stream)
                self.assertEqual(
                    snapshot.source_metadata["source_name"], expected
                )

        path_named_stream = io.BytesIO(raw)
        path_named_stream.name = Path(r"C:\Users\alice\path_stream.csv")
        snapshot = load_csv(path_named_stream)
        self.assertEqual(
            snapshot.source_metadata["source_name"], "path_stream.csv"
        )

    def test_root_and_relative_path_names_use_safe_fallbacks(self):
        raw = b"id,value\n1,alpha\n"
        for supplied in ("/", "\\", "C:\\", "C:/", "C:", ".", "..", "dir/.."):
            with self.subTest(source_name=supplied):
                snapshot = load_csv(
                    io.BytesIO(raw), source_name=supplied
                )
                self.assertEqual(
                    snapshot.source_metadata["source_name"], "<source>"
                )

        for supplied in ("/", "C:\\", ".", "dir/.."):
            with self.subTest(stream_name=supplied):
                stream = io.BytesIO(raw)
                stream.name = supplied
                snapshot = load_csv(stream)
                self.assertEqual(
                    snapshot.source_metadata["source_name"], "<stream>"
                )

        self.assertEqual(_source_display_name(Path("/")), "<path>")
        self.assertEqual(_source_display_name(Path("C:\\")), "<path>")
        self.assertEqual(_source_display_name(Path(".")), "<path>")
        self.assertEqual(
            _source_display_name(Path(r"C:\Users\alice\local.csv")),
            "local.csv",
        )
        self.assertEqual(
            _validate_source_name(r"C:\Users\alice\explicit.csv"),
            "explicit.csv",
        )
        self.assertEqual(_validate_source_name("/"), "<source>")

    def test_non_decode_unicode_error_converted_to_csv_load_error(self):
        with self.assertRaises(CsvLoadError) as ctx:
            load_csv(
                io.BytesIO(b"id,value\n1,alpha\n"),
                source_name="undefined_encoding.csv",
                encoding="undefined",
            )

        message = str(ctx.exception)
        self.assertIn("undefined", message)
        self.assertIsInstance(ctx.exception.__cause__, UnicodeError)

    def test_explicit_delimiter_supported_and_validated(self):
        path = self.write_csv("semicolon.csv", "a;b\n1;2\n")

        snapshot = load_csv(path, delimiter=";")

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].values.tolist(), [["1", "2"]]
        )
        self.assertEqual(snapshot.source_metadata["delimiter"], ";")

        for invalid in ("", ";;", "\n", "\r", "\x00"):
            with self.subTest(delimiter=invalid):
                with self.assertRaises(CsvLoadError):
                    load_csv(path, delimiter=invalid)

    def test_quote_delimiter_rejected_as_csv_load_error(self):
        path = self.write_csv("valid.csv", "a,b\n1,2\n")

        with self.assertRaisesRegex(CsvLoadError, "quote"):
            load_csv(path, delimiter='"')

    def test_comma_semicolon_and_tab_delimiters_supported(self):
        cases = [
            ("comma", ",", "a,b\n1,2\n"),
            ("semicolon", ";", "a;b\n1;2\n"),
            ("tab", "\t", "a\tb\n1\t2\n"),
        ]

        for name, delimiter, content in cases:
            with self.subTest(delimiter=name):
                path = self.write_csv(f"{name}.csv", content)
                snapshot = load_csv(path, delimiter=delimiter)

                self.assertEqual(
                    snapshot.tables[CSV_TABLE_NAME].values.tolist(),
                    [["1", "2"]],
                )
                self.assertEqual(
                    snapshot.source_metadata["delimiter"], delimiter
                )

    def test_quoted_fields_containing_selected_delimiter_are_preserved(self):
        cases = [
            ("comma", ",", 'a,b\n"x,y",z\n', [["x,y", "z"]]),
            ("semicolon", ";", 'a;b\n"x;y";z\n', [["x;y", "z"]]),
            ("tab", "\t", 'a\tb\n"x\ty"\tz\n', [["x\ty", "z"]]),
        ]

        for name, delimiter, content, expected in cases:
            with self.subTest(delimiter=name):
                path = self.write_csv(f"quoted_{name}.csv", content)
                snapshot = load_csv(path, delimiter=delimiter)

                self.assertEqual(
                    snapshot.tables[CSV_TABLE_NAME].values.tolist(), expected
                )
                self.assertEqual(
                    snapshot.source_metadata["delimiter"], delimiter
                )

    def test_pipe_delimiter_accepted_and_parsed(self):
        path = self.write_csv("pipe.csv", "a|b\n1|2\n")

        snapshot = load_csv(path, delimiter="|")

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].values.tolist(), [["1", "2"]]
        )
        self.assertEqual(snapshot.source_metadata["delimiter"], "|")

    def test_non_string_delimiters_rejected_as_csv_load_error(self):
        path = self.write_csv("valid.csv", "a,b\n1,2\n")

        for invalid in (None, 123):
            with self.subTest(delimiter=invalid):
                with self.assertRaisesRegex(CsvLoadError, "delimiter"):
                    load_csv(path, delimiter=invalid)

    def test_max_file_bytes_enforced_for_local_path_and_stream(self):
        raw = b"a\n1\n"
        path = self.write_csv("size.csv", raw)

        with self.assertRaises(CsvResourceLimitError):
            load_csv(path, max_file_bytes=len(raw) - 1)
        with self.assertRaises(CsvResourceLimitError):
            load_csv(
                io.BytesIO(raw),
                source_name="size.csv",
                max_file_bytes=len(raw) - 1,
            )

        self.assertEqual(
            load_csv(path, max_file_bytes=len(raw)).source_metadata["size_bytes"],
            len(raw),
        )

    def test_max_columns_enforced(self):
        path = self.write_csv("wide.csv", "a,b,c\n1,2,3\n")

        with self.assertRaises(CsvResourceLimitError):
            load_csv(path, max_columns=2)

        snapshot = load_csv(path, max_columns=3)
        self.assertEqual(
            list(snapshot.tables[CSV_TABLE_NAME].columns), ["a", "b", "c"]
        )

    def test_max_cells_enforced_on_loaded_table(self):
        path = self.write_csv("cells.csv", "a,b\n1,2\n3,4\n5,6\n")

        with self.assertRaises(CsvResourceLimitError):
            load_csv(path, max_rows=10, max_cells=5)

        snapshot = load_csv(path, max_rows=2, max_cells=4)
        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].values.tolist(),
            [["1", "2"], ["3", "4"]],
        )

    def test_max_field_size_enforced(self):
        path = self.write_csv("field.csv", "a,b\n12345,x\n")

        with self.assertRaises(CsvResourceLimitError):
            load_csv(path, max_field_size=4)

        snapshot = load_csv(path, max_field_size=5)
        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].values.tolist(), [["12345", "x"]]
        )

    def test_max_field_size_override_above_csv_module_default(self):
        value = "x" * 140_000
        raw = f"a\n{value}\n".encode("utf-8")
        path = self.write_csv("large_field.csv", raw)

        snapshot = load_csv(path, max_field_size=140_000)

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].iloc[0, 0], value
        )

    def test_invalid_limit_values_rejected(self):
        path = self.write_csv("limits.csv", "a\n1\n")
        cases = [
            ("max_file_bytes", 0),
            ("max_file_bytes", -1),
            ("max_file_bytes", True),
            ("max_rows", 0),
            ("max_rows", -1),
            ("max_rows", True),
            ("max_columns", 0),
            ("max_columns", -1),
            ("max_cells", 0),
            ("max_cells", -1),
            ("max_field_size", 0),
            ("max_field_size", -1),
            ("seed", True),
            ("seed", "42"),
        ]
        for parameter, value in cases:
            with self.subTest(parameter=parameter, value=value):
                with self.assertRaises(ValueError):
                    load_csv(path, **{parameter: value})

    def test_reservoir_sample_is_seeded_ordered_and_records_full_source(self):
        raw = (
            "id,value\n"
            + "".join(f"{index},v{index}\n" for index in range(10))
        ).encode("utf-8")
        path = self.write_csv("sample_rows.csv", raw)

        snapshot = load_csv(path, max_rows=4, seed=DEFAULT_SEED)

        frame = snapshot.tables[CSV_TABLE_NAME]
        self.assertEqual(frame["id"].tolist(), ["1", "2", "5", "9"])
        self.assertEqual(frame["value"].tolist(), ["v1", "v2", "v5", "v9"])
        self.assertEqual(snapshot.sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(snapshot.source_metadata["size_bytes"], len(raw))
        self.assertEqual(
            snapshot.sampling_metadata[CSV_TABLE_NAME],
            {
                "sampled": True,
                "source_rows": 10,
                "loaded_rows": 4,
                "strategy": "reservoir_sampling",
                "seed": DEFAULT_SEED,
                "max_rows": 4,
            },
        )

    def test_reservoir_sampling_is_deterministic(self):
        raw = (
            "id\n" + "".join(f"{index}\n" for index in range(12))
        ).encode("utf-8")

        first = load_csv(io.BytesIO(raw), source_name="sample.csv", max_rows=5, seed=42)
        second = load_csv(io.BytesIO(raw), source_name="sample.csv", max_rows=5, seed=42)

        pd.testing.assert_frame_equal(
            first.tables[CSV_TABLE_NAME], second.tables[CSV_TABLE_NAME]
        )
        self.assertEqual(first.sampling_metadata, second.sampling_metadata)
        self.assertEqual(first.sha256, second.sha256)

    def test_equal_to_row_limit_is_not_sampled(self):
        raw = b"id\n0\n1\n2\n3\n"

        snapshot = load_csv(io.BytesIO(raw), source_name="exact.csv", max_rows=4)

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME]["id"].tolist(), ["0", "1", "2", "3"]
        )
        sampling = snapshot.sampling_metadata[CSV_TABLE_NAME]
        self.assertFalse(sampling["sampled"])
        self.assertEqual(sampling["source_rows"], 4)
        self.assertEqual(sampling["loaded_rows"], 4)
        self.assertEqual(sampling["strategy"], "full")

    def test_max_rows_none_loads_every_row(self):
        raw = b"id\n0\n1\n2\n"

        snapshot = load_csv(io.BytesIO(raw), source_name="all.csv", max_rows=None)

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME]["id"].tolist(), ["0", "1", "2"]
        )
        sampling = snapshot.sampling_metadata[CSV_TABLE_NAME]
        self.assertFalse(sampling["sampled"])
        self.assertEqual(sampling["loaded_rows"], 3)
        self.assertIsNone(sampling["max_rows"])

    def test_rows_not_retained_are_still_validated(self):
        raw = (
            "a,b\n"
            + "".join(f"{index},ok\n" for index in range(9))
            + "9,too,many\n"
        )

        with self.assertRaisesRegex(CsvLoadError, "expected 2"):
            load_csv(io.BytesIO(raw.encode("utf-8")), source_name="bad.csv", max_rows=3)

    def test_csv_field_size_limit_restored_after_success_and_failure(self):
        original = csv.field_size_limit()
        self.addCleanup(csv.field_size_limit, original)
        path = self.write_csv("restore.csv", "a\n12345\n")

        load_csv(path, max_field_size=10)
        self.assertEqual(csv.field_size_limit(), original)

        with self.assertRaises(CsvResourceLimitError):
            load_csv(path, max_field_size=4)

        self.assertEqual(csv.field_size_limit(), original)

    def test_concurrent_loads_with_different_field_limits_restore_global_limit(self):
        original = csv.field_size_limit()
        self.addCleanup(csv.field_size_limit, original)
        worker_a_started = threading.Event()
        worker_a_errors = []
        worker_b_errors = []
        worker_b_values = []

        def run_worker_a():
            try:
                load_csv(
                    DelayedBinaryStream(
                        b"a\n" + b"x" * 100 + b"\n",
                        started_event=worker_a_started,
                        delay=0.1,
                    ),
                    source_name="worker_a.csv",
                    max_field_size=50,
                )
            except Exception as exc:
                worker_a_errors.append(exc)
            else:
                worker_a_errors.append(AssertionError("worker A should fail"))

        def run_worker_b():
            try:
                snapshot = load_csv(
                    DelayedBinaryStream(
                        b"a\n1234567890\n",
                        delay=0.2,
                    ),
                    source_name="worker_b.csv",
                    max_field_size=1000,
                )
                worker_b_values.append(snapshot.tables[CSV_TABLE_NAME].iat[0, 0])
            except Exception as exc:
                worker_b_errors.append(exc)

        thread_a = threading.Thread(target=run_worker_a)
        thread_b = threading.Thread(target=run_worker_b)
        thread_a.start()
        self.assertTrue(worker_a_started.wait(timeout=2.0))
        thread_b.start()
        thread_a.join(timeout=5.0)
        thread_b.join(timeout=5.0)

        self.assertFalse(thread_a.is_alive())
        self.assertFalse(thread_b.is_alive())
        self.assertEqual(len(worker_a_errors), 1)
        self.assertIsInstance(worker_a_errors[0], CsvResourceLimitError)
        self.assertEqual(worker_b_errors, [])
        self.assertEqual(worker_b_values, ["1234567890"])
        self.assertEqual(csv.field_size_limit(), original)

    def test_sha256_covers_entire_multi_chunk_source(self):
        raw = (
            "id,value\n"
            + "".join(f"{index},v{index}\n" for index in range(7000))
        ).encode("utf-8")
        self.assertGreater(len(raw), 64 * 1024)

        snapshot = load_csv(io.BytesIO(raw), source_name="large.csv")

        self.assertEqual(snapshot.sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(snapshot.source_metadata["size_bytes"], len(raw))
        self.assertEqual(
            snapshot.sampling_metadata[CSV_TABLE_NAME]["source_rows"], 7000
        )
        self.assertEqual(
            snapshot.sampling_metadata[CSV_TABLE_NAME]["loaded_rows"], 7000
        )

    def test_wide_row_rejected_before_entire_large_line_is_read(self):
        payload = b"a,b\n" + (b"1," * 200_000) + b"1\n"
        stream = io.BytesIO(payload)

        with self.assertRaisesRegex(CsvResourceLimitError, "max_columns"):
            load_csv(stream, source_name="wide.csv", max_columns=5)

        self.assertFalse(stream.closed)
        self.assertLess(stream.tell(), len(payload))

    def test_quoted_multiline_delimiters_and_escaped_quotes_with_small_max_columns(self):
        field = 'line1,with,commas\n"quoted",end'
        encoded_field = '"' + field.replace('"', '""') + '"'
        raw = f"a,b\n{encoded_field},z\n".encode("utf-8")

        snapshot = load_csv(
            io.BytesIO(raw),
            source_name="quoted_multiline.csv",
            max_columns=2,
        )

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].values.tolist(), [[field, "z"]]
        )

    def test_quoted_field_escaped_quote_across_scan_chunk_boundary(self):
        x_count = 65_532
        expected = "x" * x_count + '"' + "y"
        raw = ('a\n"' + "x" * x_count + '""y"\n').encode("utf-8")

        snapshot = load_csv(
            io.BytesIO(raw),
            source_name="boundary.csv",
            max_field_size=70_000,
        )

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].iat[0, 0], expected
        )

    def test_crlf_split_across_scan_chunk_boundary(self):
        row1 = "1," + "x" * 65_528 + "\r\n"
        self.assertEqual(len("a,b\r\n") + len(row1), 65_537)
        raw = ("a,b\r\n" + row1 + "2,y\r\n").encode("utf-8")

        snapshot = load_csv(io.BytesIO(raw), source_name="crlf.csv")

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].values.tolist(),
            [["1", "x" * 65_528], ["2", "y"]],
        )

    def test_max_field_size_counts_decoded_characters_not_source_bytes(self):
        accepted_raw = ("a\n" + "\u00e9" * 4 + "\n").encode("utf-8")
        self.assertGreater(len(("\u00e9" * 4).encode("utf-8")), 4)
        self.assertGreater(len(accepted_raw), 4)

        snapshot = load_csv(
            io.BytesIO(accepted_raw),
            source_name="multibyte.csv",
            max_field_size=4,
        )

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].iat[0, 0], "\u00e9" * 4
        )

        rejected_raw = ("a\n" + "\u00e9" * 5 + "\n").encode("utf-8")
        with self.assertRaisesRegex(CsvResourceLimitError, "characters"):
            load_csv(
                io.BytesIO(rejected_raw),
                source_name="multibyte.csv",
                max_field_size=4,
            )

    def test_non_text_encodings_rejected_as_csv_load_error(self):
        path = self.write_csv("codec.csv", "a\n1\n")

        for encoding in ("hex", "base64_codec", "rot_13"):
            with self.subTest(encoding=encoding):
                with self.assertRaises(CsvLoadError):
                    load_csv(path, encoding=encoding)

    def test_bytearray_and_memoryview_size_checked_before_copy(self):
        raw = b"a,b\n1,2\n"

        for name, source in (
            ("bytearray", bytearray(raw)),
            ("memoryview", memoryview(raw)),
        ):
            with self.subTest(source=name):
                with self.assertRaises(CsvResourceLimitError):
                    load_csv(
                        source,
                        source_name=f"{name}.csv",
                        max_file_bytes=len(raw) - 1,
                    )

                snapshot = load_csv(
                    source,
                    source_name=f"{name}.csv",
                    max_file_bytes=len(raw),
                )
                self.assertEqual(
                    snapshot.tables[CSV_TABLE_NAME].values.tolist(),
                    [["1", "2"]],
                )

    def test_quotes_inside_unquoted_fields_are_literal(self):
        snapshot = load_csv(
            io.BytesIO(b'a,b\nx"y,z"w\n'),
            source_name="literal_quotes.csv",
        )

        self.assertEqual(
            snapshot.tables[CSV_TABLE_NAME].values.tolist(),
            [['x"y', 'z"w']],
        )

        with self.assertRaises(CsvLoadError):
            load_csv(
                io.BytesIO(b'a,b\n"x"y,z\n'),
                source_name="bad_quote.csv",
            )

    def test_errors_in_rows_beyond_retained_sample_rejected(self):
        valid = b"a,b\n0,ok\n1,ok\n2,ok\n"
        cases = [
            ("width", valid + b"3,ok,extra\n", CsvResourceLimitError),
            ("field_size", valid + b"3," + b"x" * 10 + b"\n", CsvResourceLimitError),
            ("blank_row", valid + b"\n", CsvLoadError),
            ("nul", valid + b"3,\x00\n", CsvLoadError),
            ("encoding", valid + b"3,\xff\n", CsvLoadError),
        ]

        for name, payload, expected_error in cases:
            with self.subTest(name=name):
                with self.assertRaises(expected_error):
                    load_csv(
                        io.BytesIO(payload),
                        source_name=f"{name}.csv",
                        max_rows=2,
                        max_columns=2,
                        max_field_size=5,
                    )

    def test_caller_stream_remains_open_after_parse_error(self):
        stream = io.BytesIO(b"a,b\n1,2,3\n")

        with self.assertRaises(CsvLoadError):
            load_csv(stream, source_name="bad_width.csv")

        self.assertFalse(stream.closed)

    def test_default_sampling_seed_when_omitted(self):
        raw = (
            "id,value\n"
            + "".join(f"{index},v{index}\n" for index in range(10))
        ).encode("utf-8")

        snapshot = load_csv(
            io.BytesIO(raw),
            source_name="default_seed.csv",
            max_rows=4,
        )

        frame = snapshot.tables[CSV_TABLE_NAME]
        self.assertEqual(frame["id"].tolist(), ["1", "2", "5", "9"])
        sampling = snapshot.sampling_metadata[CSV_TABLE_NAME]
        self.assertTrue(sampling["sampled"])
        self.assertEqual(sampling["source_rows"], 10)
        self.assertEqual(sampling["loaded_rows"], 4)
        self.assertEqual(sampling["strategy"], "reservoir_sampling")
        self.assertEqual(sampling["seed"], DEFAULT_SEED)

    def test_max_cells_behavior_with_sampling(self):
        raw = (
            "id,value\n"
            + "".join(f"{index},v{index}\n" for index in range(10))
        ).encode("utf-8")

        snapshot = load_csv(
            io.BytesIO(raw),
            source_name="sampled_cells.csv",
            max_rows=4,
            max_cells=8,
        )

        frame = snapshot.tables[CSV_TABLE_NAME]
        self.assertEqual(frame.shape, (4, 2))
        sampling = snapshot.sampling_metadata[CSV_TABLE_NAME]
        self.assertTrue(sampling["sampled"])
        self.assertEqual(sampling["source_rows"], 10)
        self.assertEqual(sampling["loaded_rows"], 4)

        with self.assertRaises(CsvResourceLimitError):
            load_csv(
                io.BytesIO(raw),
                source_name="sampled_cells.csv",
                max_rows=4,
                max_cells=7,
            )


if __name__ == "__main__":
    unittest.main()
