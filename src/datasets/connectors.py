from __future__ import annotations

import io
import ntpath
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO

from src.datasets.adapters import AdapterError, SourcePayload

__all__ = [
    "DEFAULT_FORMAT_NAME",
    "BinaryStreamConnector",
    "BytesConnector",
    "LocalFileConnector",
]

DEFAULT_FORMAT_NAME = "csv"


def _safe_leaf_name(value: str | Path, fallback: str) -> str:
    """Return a cross-platform leaf filename without exposing parent directories."""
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


def _validate_format_name(format_name: Any) -> str:
    if not isinstance(format_name, str) or not format_name.strip():
        raise AdapterError("format_name must be a non-empty string.")
    return format_name.strip().lower()


def _validate_source_name(source_name: Any, fallback: str) -> str | None:
    if source_name is None:
        return None
    if not isinstance(source_name, str) or not source_name.strip():
        raise AdapterError("source_name must be a non-empty string.")
    return _safe_leaf_name(source_name, fallback)


def _copy_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise AdapterError("metadata must be a mapping.")
    return dict(metadata)


class LocalFileConnector:
    """Connector that references a local regular file without reading it."""

    connector_type = "local_file"

    def __init__(
        self,
        path: str | Path,
        *,
        format_name: str = DEFAULT_FORMAT_NAME,
        source_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(path, str):
            if not path.strip():
                raise AdapterError("path must be a non-empty string or Path.")
            resolved_path = Path(path)
        elif isinstance(path, Path):
            if not str(path).strip():
                raise AdapterError("path must be a non-empty string or Path.")
            resolved_path = path
        else:
            raise AdapterError("path must be a string or Path.")

        self._path = resolved_path
        self._format_name = _validate_format_name(format_name)
        self._source_name = _validate_source_name(source_name, "<path>")
        self._metadata = _copy_metadata(metadata)

    def connect(self) -> SourcePayload:
        label = _safe_leaf_name(self._path, "<path>")
        try:
            if not self._path.exists():
                raise AdapterError(f"File not found: {label}")
            if not self._path.is_file():
                raise AdapterError(f"Path is not a regular file: {label}")
        except OSError as exc:
            reason = exc.strerror or exc.__class__.__name__
            raise AdapterError(
                f"Unable to access file {label}: {reason}"
            ) from exc

        return SourcePayload(
            handle=self._path,
            format_name=self._format_name,
            connector_type=self.connector_type,
            source_name=self._source_name or label,
            metadata=self._metadata,
        )


class BytesConnector:
    """Connector that wraps an in-memory bytes-like object without copying it."""

    connector_type = "bytes"

    def __init__(
        self,
        data: bytes | bytearray | memoryview,
        *,
        format_name: str = DEFAULT_FORMAT_NAME,
        source_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise AdapterError(
                "data must be bytes, bytearray, or memoryview."
            )

        self._data = data
        self._format_name = _validate_format_name(format_name)
        self._source_name = _validate_source_name(source_name, "<memory>")
        self._metadata = _copy_metadata(metadata)

    def connect(self) -> SourcePayload:
        return SourcePayload(
            handle=self._data,
            format_name=self._format_name,
            connector_type=self.connector_type,
            source_name=self._source_name or "<memory>",
            metadata=self._metadata,
        )


def _validate_binary_stream(stream: Any) -> None:
    if isinstance(stream, io.TextIOBase) or not callable(
        getattr(stream, "read", None)
    ):
        raise AdapterError("stream must be a binary readable stream.")
    closed = getattr(stream, "closed", None)
    if isinstance(closed, bool) and closed:
        raise AdapterError("stream is closed.")


class BinaryStreamConnector:
    """Connector that exposes a caller-owned binary readable stream as-is.

    Note: Standard text streams (``io.TextIOBase``) and streams reporting a
    boolean ``closed=True`` attribute are rejected without reading. Arbitrary
    duck-typed objects with a callable ``read`` method cannot be guaranteed to
    yield bytes without reading from them; byte-type validation happens when
    the adapter consumes the stream.
    """

    connector_type = "binary_stream"

    def __init__(
        self,
        stream: BinaryIO,
        *,
        format_name: str = DEFAULT_FORMAT_NAME,
        source_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        _validate_binary_stream(stream)

        self._stream = stream
        self._format_name = _validate_format_name(format_name)
        self._source_name = _validate_source_name(source_name, "<stream>")
        self._metadata = _copy_metadata(metadata)

    def connect(self) -> SourcePayload:
        _validate_binary_stream(self._stream)

        if self._source_name is not None:
            resolved_name = self._source_name
        else:
            stream_name = getattr(self._stream, "name", None)
            if isinstance(stream_name, (str, Path)) and str(stream_name).strip():
                resolved_name = _safe_leaf_name(stream_name, "<stream>")
            else:
                resolved_name = "<stream>"

        return SourcePayload(
            handle=self._stream,
            format_name=self._format_name,
            connector_type=self.connector_type,
            source_name=resolved_name,
            metadata=self._metadata,
        )
