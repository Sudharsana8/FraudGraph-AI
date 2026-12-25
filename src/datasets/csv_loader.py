from __future__ import annotations

import codecs
import csv
import hashlib
import io
import ntpath
import random
import re
import sys
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

from src.datasets.snapshot import DatasetSnapshot

CSV_TABLE_NAME = "data"
DEFAULT_ENCODING = "utf-8-sig"
DEFAULT_DELIMITER = ","
DEFAULT_LOCAL_MAX_FILE_BYTES = 300 * 1024 * 1024
DEFAULT_STREAM_MAX_FILE_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_ROWS = 100_000
DEFAULT_MAX_COLUMNS = 500
DEFAULT_MAX_CELLS = 2_000_000
# Decoded field length in characters, not source bytes.
DEFAULT_MAX_FIELD_SIZE = 64 * 1024
DEFAULT_SEED = 42

_LINE_SCAN_CHUNK_CHARS = 64 * 1024
_LINE_ENDING_RE = re.compile(r"\r\n|\r|\n")
_CSV_FIELD_SIZE_LIMIT_LOCK = threading.RLock()


class CsvLoadError(ValueError):
    """Raised when a CSV source cannot be loaded safely."""


class CsvResourceLimitError(CsvLoadError):
    """Raised when a configured CSV loader resource limit is exceeded."""


def _os_error_reason(exc: BaseException) -> str:
    if isinstance(exc, OSError):
        return exc.strerror or exc.__class__.__name__
    return exc.__class__.__name__


def _path_leaf(value: str | Path, fallback: str) -> str:
    text = str(value)
    if not text.strip():
        return fallback
    _, tail = ntpath.splitdrive(text)
    stripped = tail.rstrip("/\\")
    if not stripped.strip():
        return fallback
    leaf = re.split(r"[/\\]", stripped)[-1]
    if not leaf.strip() or leaf in {".", ".."}:
        return fallback
    return leaf


def _source_display_name(path: Path) -> str:
    return _path_leaf(path, "<path>")


class _BoundedHashingReader(io.RawIOBase):
    def __init__(self, stream: BinaryIO, max_bytes: int) -> None:
        self._stream = stream
        self._max_bytes = max_bytes
        self._hasher = hashlib.sha256()
        self._bytes_read = 0
        self._eof = False

    @property
    def bytes_read(self) -> int:
        return self._bytes_read

    @property
    def eof(self) -> bool:
        return self._eof

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        if len(buffer) == 0:
            return 0
        if self._eof:
            return 0
        try:
            chunk = self._stream.read(len(buffer))
        except (OSError, ValueError) as exc:
            raise CsvLoadError(
                f"Unable to read CSV source: {_os_error_reason(exc)}"
            ) from exc
        if chunk is None:
            raise CsvLoadError("Binary stream returned no data instead of bytes.")
        if isinstance(chunk, str) or not isinstance(
            chunk, (bytes, bytearray, memoryview)
        ):
            raise CsvLoadError("CSV source must be a binary stream.")
        data = bytes(chunk)
        if not data:
            self._eof = True
            return 0
        if len(data) > len(buffer):
            raise CsvLoadError("Binary stream returned more data than requested.")
        total = self._bytes_read + len(data)
        if total > self._max_bytes:
            raise CsvResourceLimitError(
                f"CSV source exceeds max_file_bytes of {self._max_bytes} bytes."
            )
        self._hasher.update(data)
        self._bytes_read = total
        buffer[: len(data)] = data
        return len(data)


@contextmanager
def _temporary_field_size_limit(limit: int):
    with _CSV_FIELD_SIZE_LIMIT_LOCK:
        previous = csv.field_size_limit()
        csv.field_size_limit(min(limit, sys.maxsize))
        try:
            yield
        finally:
            csv.field_size_limit(previous)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _validate_seed(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("seed must be an integer.")
    return value


def _validate_encoding(encoding: Any) -> str:
    if not isinstance(encoding, str) or not encoding.strip():
        raise CsvLoadError("encoding must be a non-empty string.")
    try:
        codecs.lookup(encoding)
        probe = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    except (LookupError, ValueError) as exc:
        raise CsvLoadError(
            f"Encoding {encoding!r} is not a supported text encoding."
        ) from exc
    probe.close()
    return encoding


def _validate_delimiter(delimiter: Any) -> str:
    if (
        not isinstance(delimiter, str)
        or len(delimiter) != 1
        or delimiter in "\r\n\x00\""
    ):
        raise CsvLoadError(
            "delimiter must be a single character other than a newline, "
            "NUL, or quote character."
        )
    return delimiter


def _validate_source_name(source_name: Any) -> str | None:
    if source_name is None:
        return None
    if not isinstance(source_name, str) or not source_name.strip():
        raise CsvLoadError("source_name must be a non-empty string.")
    return _path_leaf(source_name, "<source>")


def _validate_header(header: list[str], max_columns: int) -> None:
    if not header:
        raise CsvLoadError("CSV header is blank.")
    if len(header) > max_columns:
        raise CsvResourceLimitError(
            f"CSV header has {len(header)} columns, exceeding "
            f"max_columns of {max_columns}."
        )

    seen: dict[str, str] = {}
    for position, name in enumerate(header, start=1):
        normalized = " ".join(name.split())
        if not normalized:
            raise CsvLoadError(
                f"CSV header contains a blank column name at position {position}."
            )
        if normalized in seen:
            raise CsvLoadError(
                f"Duplicate or whitespace-colliding header {name!r} at "
                f"position {position}; collides with {seen[normalized]!r}."
            )
        seen[normalized] = name


class _ColumnLimitScanner:
    """Reject excessive columns before csv.reader materializes a row."""

    def __init__(self, delimiter: str, max_columns: int) -> None:
        self._delimiter = delimiter
        self._max_columns = max_columns
        self._field_count = 1
        self._in_quotes = False
        self._at_field_start = True
        self._pending_quote = False
        self._record_number = 1

    def _raise_column_limit(self) -> None:
        label = "header" if self._record_number == 1 else "row"
        raise CsvResourceLimitError(
            f"CSV {label} exceeds max_columns of {self._max_columns}."
        )

    def scan(self, text: str) -> None:
        if not text:
            return

        i = 0
        length = len(text)
        if self._pending_quote:
            self._pending_quote = False
            if text[0] == '"':
                i = 1
            else:
                self._in_quotes = False
                self._at_field_start = False

        while i < length:
            char = text[i]
            if self._in_quotes:
                if char == '"':
                    if i + 1 < length:
                        if text[i + 1] == '"':
                            i += 2
                        else:
                            self._in_quotes = False
                            self._at_field_start = False
                            i += 1
                    else:
                        self._pending_quote = True
                        i += 1
                else:
                    i += 1
                continue

            if char == self._delimiter:
                self._field_count += 1
                if self._field_count > self._max_columns:
                    self._raise_column_limit()
                self._at_field_start = True
                i += 1
                continue

            if char == '"' and self._at_field_start:
                self._in_quotes = True
                self._at_field_start = False
                i += 1
                continue

            if char in "\r\n":
                if char == "\r" and i + 1 < length and text[i + 1] == "\n":
                    i += 2
                else:
                    i += 1
                self._field_count = 1
                self._at_field_start = True
                self._record_number += 1
                continue

            # Match csv's strict mode: quotes inside unquoted fields are literal.
            self._at_field_start = False
            i += 1


def _iter_guarded_lines(
    text_stream: io.TextIOBase,
    *,
    delimiter: str,
    max_columns: int,
) -> Iterator[str]:
    """Guard column counts while yielding complete physical lines to csv.reader.

    A single physical line still accumulates up to max_file_bytes because
    csv.reader requires complete lines; avoiding that residual allocation would
    require replacing csv.reader with a streaming CSV parser.
    """
    scanner = _ColumnLimitScanner(delimiter, max_columns)
    line_parts: list[str] = []
    carry = ""

    while True:
        chunk = text_stream.read(_LINE_SCAN_CHUNK_CHARS)
        if not chunk:
            if carry:
                scanner.scan(carry)
                line_parts.append(carry)
            if line_parts:
                yield "".join(line_parts)
            return

        if "\x00" in chunk:
            raise CsvLoadError("CSV source contains NUL characters.")

        data = carry + chunk
        carry = ""
        if data.endswith("\r"):
            carry = "\r"
            data = data[:-1]

        start = 0
        for match in _LINE_ENDING_RE.finditer(data):
            end = match.end()
            segment = data[start:end]
            scanner.scan(segment)
            line_parts.append(segment)
            yield "".join(line_parts)
            line_parts.clear()
            start = end

        if start < len(data):
            tail = data[start:]
            scanner.scan(tail)
            line_parts.append(tail)


def _parse_csv(
    text_stream: io.TextIOBase,
    *,
    encoding: str,
    delimiter: str,
    max_rows: int | None,
    max_columns: int,
    max_cells: int,
    max_field_size: int,
    seed: int,
) -> tuple[pd.DataFrame, int, int, bool]:
    rng = random.Random(seed)
    try:
        with _temporary_field_size_limit(max_field_size):
            reader = csv.reader(
                _iter_guarded_lines(
                    text_stream,
                    delimiter=delimiter,
                    max_columns=max_columns,
                ),
                delimiter=delimiter,
                strict=True,
            )
            try:
                header = next(reader)
            except StopIteration:
                raise CsvLoadError("CSV source is empty.") from None

            _validate_header(header, max_columns)
            column_count = len(header)
            reservoir: list[tuple[int, list[str]]] = []
            source_rows = 0

            for row in reader:
                row_number = source_rows + 2
                if not row:
                    raise CsvLoadError(
                        f"CSV row {row_number} is blank; internal blank rows "
                        "are not allowed."
                    )
                if len(row) != column_count:
                    raise CsvLoadError(
                        f"CSV row {row_number} has {len(row)} columns; "
                        f"expected {column_count}."
                    )
                for column_index, cell in enumerate(row, start=1):
                    if len(cell) > max_field_size:
                        raise CsvResourceLimitError(
                            f"Field at row {row_number}, column {column_index} "
                            f"exceeds max_field_size of {max_field_size} characters."
                        )

                if max_rows is None or source_rows < max_rows:
                    reservoir.append((source_rows, row))
                    if len(reservoir) * column_count > max_cells:
                        raise CsvResourceLimitError(
                            f"Loaded table would contain "
                            f"{len(reservoir) * column_count} cells, exceeding "
                            f"max_cells of {max_cells}."
                        )
                else:
                    selected = rng.randrange(source_rows + 1)
                    if selected < max_rows:
                        reservoir[selected] = (source_rows, row)
                source_rows += 1

            if source_rows == 0:
                raise CsvLoadError(
                    "CSV source contains a header but no data rows."
                )
    except CsvLoadError:
        raise
    except UnicodeError as exc:
        raise CsvLoadError(
            f"Unable to decode CSV source using {encoding!r}: {exc}"
        ) from exc
    except csv.Error as exc:
        if "field larger than field limit" in str(exc):
            raise CsvResourceLimitError(
                f"CSV field exceeds max_field_size of {max_field_size} characters."
            ) from exc
        raise CsvLoadError(f"Malformed CSV source: {exc}") from exc

    reservoir.sort(key=lambda item: item[0])
    rows = [row for _, row in reservoir]
    frame = pd.DataFrame(rows, columns=header)
    is_sampled = max_rows is not None and source_rows > max_rows
    return frame, source_rows, len(rows), is_sampled


def load_csv(
    source: str | Path | bytes | bytearray | memoryview | BinaryIO,
    *,
    source_name: str | None = None,
    encoding: str = DEFAULT_ENCODING,
    delimiter: str = DEFAULT_DELIMITER,
    max_file_bytes: int | None = None,
    max_rows: int | None = DEFAULT_MAX_ROWS,
    max_columns: int = DEFAULT_MAX_COLUMNS,
    max_cells: int = DEFAULT_MAX_CELLS,
    max_field_size: int = DEFAULT_MAX_FIELD_SIZE,
    seed: int = DEFAULT_SEED,
) -> DatasetSnapshot:
    """Load a CSV source into a DatasetSnapshot.

    max_field_size limits decoded field length in characters, not raw bytes.
    """
    explicit_name = _validate_source_name(source_name)
    encoding = _validate_encoding(encoding)
    delimiter = _validate_delimiter(delimiter)
    _validate_positive_int(max_columns, "max_columns")
    _validate_positive_int(max_cells, "max_cells")
    _validate_positive_int(max_field_size, "max_field_size")
    _validate_seed(seed)
    if max_rows is not None:
        _validate_positive_int(max_rows, "max_rows")
    if max_file_bytes is not None:
        _validate_positive_int(max_file_bytes, "max_file_bytes")

    with ExitStack() as stack:
        if isinstance(source, (str, Path)):
            path = Path(source)
            label = _source_display_name(path)
            try:
                if not path.exists():
                    raise CsvLoadError(f"CSV file not found: {label}")
                if not path.is_file():
                    raise CsvLoadError(
                        f"CSV path is not a regular file: {label}"
                    )
                file_bytes = path.stat().st_size
            except OSError as exc:
                raise CsvLoadError(
                    f"Unable to access CSV file {label}: "
                    f"{_os_error_reason(exc)}"
                ) from exc
            limit = (
                DEFAULT_LOCAL_MAX_FILE_BYTES
                if max_file_bytes is None
                else max_file_bytes
            )
            if file_bytes > limit:
                raise CsvResourceLimitError(
                    f"CSV source exceeds max_file_bytes of {limit} bytes."
                )
            resolved_name = explicit_name or _source_display_name(path)
            try:
                raw_stream = stack.enter_context(path.open("rb"))
            except OSError as exc:
                raise CsvLoadError(
                    f"Unable to open CSV file {label}: "
                    f"{_os_error_reason(exc)}"
                ) from exc
        elif isinstance(source, (bytes, bytearray, memoryview)):
            source_size = (
                source.nbytes if isinstance(source, memoryview) else len(source)
            )
            limit = (
                DEFAULT_STREAM_MAX_FILE_BYTES
                if max_file_bytes is None
                else max_file_bytes
            )
            if source_size > limit:
                raise CsvResourceLimitError(
                    f"CSV source exceeds max_file_bytes of {limit} bytes."
                )
            payload = bytes(source)
            resolved_name = explicit_name or "<memory>"
            raw_stream = stack.enter_context(io.BytesIO(payload))
        else:
            if isinstance(source, io.TextIOBase) or not callable(
                getattr(source, "read", None)
            ):
                raise CsvLoadError(
                    "CSV source must be a local path or a caller-provided "
                    "binary stream."
                )
            limit = (
                DEFAULT_STREAM_MAX_FILE_BYTES
                if max_file_bytes is None
                else max_file_bytes
            )
            stream_name = getattr(source, "name", None)
            if explicit_name:
                resolved_name = explicit_name
            elif isinstance(stream_name, (str, Path)) and str(stream_name).strip():
                resolved_name = _path_leaf(stream_name, "<stream>")
            else:
                resolved_name = "<stream>"
            raw_stream = source

        bounded = _BoundedHashingReader(raw_stream, limit)
        text_stream = io.TextIOWrapper(
            bounded,
            encoding=encoding,
            errors="strict",
            newline="",
        )
        try:
            frame, source_rows, loaded_rows, is_sampled = _parse_csv(
                text_stream,
                encoding=encoding,
                delimiter=delimiter,
                max_rows=max_rows,
                max_columns=max_columns,
                max_cells=max_cells,
                max_field_size=max_field_size,
                seed=seed,
            )
            if not bounded.eof:
                try:
                    trailing = text_stream.read()
                except UnicodeError as exc:
                    raise CsvLoadError(
                        f"Unable to decode CSV source using {encoding!r}: {exc}"
                    ) from exc
                if trailing:
                    raise CsvLoadError(
                        "CSV source contains unparsed trailing data."
                    )
            size_bytes = bounded.bytes_read
            sha256 = bounded.hexdigest()
        finally:
            text_stream.close()

    sampling = {
        "sampled": is_sampled,
        "source_rows": source_rows,
        "loaded_rows": loaded_rows,
        "strategy": "reservoir_sampling" if is_sampled else "full",
        "seed": seed,
        "max_rows": max_rows,
    }
    source_metadata = {
        "format": "csv",
        "source_name": resolved_name,
        "size_bytes": size_bytes,
        "encoding": encoding,
        "delimiter": delimiter,
    }
    return DatasetSnapshot(
        tables={CSV_TABLE_NAME: frame},
        primary_table=CSV_TABLE_NAME,
        source_metadata=source_metadata,
        sha256=sha256,
        sampling_metadata={CSV_TABLE_NAME: sampling},
    )
