from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from src.datasets.snapshot import DatasetSnapshot

__all__ = [
    "AdapterError",
    "DatasetAdapter",
    "SourceConnector",
    "SourcePayload",
    "adapt_source",
]


class AdapterError(ValueError):
    """Raised when a source payload or adapter contract is invalid."""


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AdapterError(f"{field_name} must be a non-empty string.")
    return value.strip()


@dataclass(frozen=True)
class SourcePayload:
    """Lightweight handoff object passed from a connector to a dataset adapter.

    Keep ``handle`` as the original source reference (for example, a ``Path``,
    ``bytes``, or binary stream) so streaming adapters do not need to buffer
    entire files in memory.
    """

    handle: Any
    format_name: str
    connector_type: str
    source_name: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.handle is None:
            raise AdapterError("handle must not be None.")

        normalized_format = _require_non_empty_str(
            self.format_name, "format_name"
        ).lower()
        object.__setattr__(self, "format_name", normalized_format)

        connector_type = _require_non_empty_str(
            self.connector_type, "connector_type"
        )
        object.__setattr__(self, "connector_type", connector_type)

        if self.source_name is not None:
            source_name = _require_non_empty_str(
                self.source_name, "source_name"
            )
            object.__setattr__(self, "source_name", source_name)

        if not isinstance(self.metadata, Mapping):
            raise AdapterError("metadata must be a mapping.")
        copied_metadata = dict(self.metadata)
        for key in copied_metadata:
            _require_non_empty_str(key, "metadata key")
        object.__setattr__(self, "metadata", MappingProxyType(copied_metadata))


@runtime_checkable
class SourceConnector(Protocol):
    """Minimal contract for connectors that acquire a raw source payload."""

    connector_type: str

    def connect(self) -> SourcePayload:
        ...


@runtime_checkable
class DatasetAdapter(Protocol):
    """Minimal contract for adapters that convert a SourcePayload into a snapshot."""

    adapter_name: str
    supported_formats: tuple[str, ...]

    def to_snapshot(self, payload: SourcePayload) -> DatasetSnapshot:
        ...


def adapt_source(
    payload: SourcePayload,
    adapters: Mapping[str, DatasetAdapter],
) -> DatasetSnapshot:
    """Resolve an adapter for ``payload.format_name`` and return its snapshot."""
    if not isinstance(payload, SourcePayload):
        raise TypeError("payload must be a SourcePayload.")
    if not isinstance(adapters, Mapping):
        raise TypeError(
            "adapters must be a mapping of format names to DatasetAdapter instances."
        )

    adapter = adapters.get(payload.format_name)
    if adapter is None:
        available = ", ".join(sorted(str(name) for name in adapters)) or "none"
        raise AdapterError(
            f"Unsupported source format {payload.format_name!r}; "
            f"registered formats: {available}."
        )

    if not isinstance(adapter, DatasetAdapter):
        raise AdapterError(
            f"Registered adapter for format {payload.format_name!r} "
            "does not implement the DatasetAdapter protocol."
        )

    raw_formats = adapter.supported_formats
    if isinstance(raw_formats, str) or not isinstance(
        raw_formats, (tuple, list, set, frozenset)
    ):
        raise AdapterError(
            f"Adapter {adapter.adapter_name!r} supported_formats must be "
            "a tuple, list, set, or frozenset of format names."
        )

    supported_formats = tuple(
        _require_non_empty_str(item, "supported_formats entry").lower()
        for item in raw_formats
    )
    if not supported_formats:
        raise AdapterError(
            f"Adapter {adapter.adapter_name!r} must declare at least one supported format."
        )
    if payload.format_name not in supported_formats:
        raise AdapterError(
            f"Adapter {adapter.adapter_name!r} does not support format "
            f"{payload.format_name!r}."
        )

    snapshot = adapter.to_snapshot(payload)
    if not isinstance(snapshot, DatasetSnapshot):
        raise AdapterError(
            f"Adapter {adapter.adapter_name!r} must return a DatasetSnapshot, "
            f"got {type(snapshot).__name__}."
        )
    return snapshot
