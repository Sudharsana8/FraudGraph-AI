from __future__ import annotations

from src.datasets.adapters import AdapterError, SourcePayload
from src.datasets.csv_loader import (
    DEFAULT_DELIMITER,
    DEFAULT_ENCODING,
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_COLUMNS,
    DEFAULT_MAX_FIELD_SIZE,
    DEFAULT_MAX_ROWS,
    DEFAULT_SEED,
    load_csv,
)
from src.datasets.snapshot import DatasetSnapshot

__all__ = ["CsvDatasetAdapter"]


class CsvDatasetAdapter:
    """DatasetAdapter that delegates CSV loading to M1's ``load_csv()``."""

    adapter_name = "csv"
    supported_formats = ("csv",)

    def __init__(
        self,
        *,
        encoding: str = DEFAULT_ENCODING,
        delimiter: str = DEFAULT_DELIMITER,
        max_file_bytes: int | None = None,
        max_rows: int | None = DEFAULT_MAX_ROWS,
        max_columns: int = DEFAULT_MAX_COLUMNS,
        max_cells: int = DEFAULT_MAX_CELLS,
        max_field_size: int = DEFAULT_MAX_FIELD_SIZE,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self._encoding = encoding
        self._delimiter = delimiter
        self._max_file_bytes = max_file_bytes
        self._max_rows = max_rows
        self._max_columns = max_columns
        self._max_cells = max_cells
        self._max_field_size = max_field_size
        self._seed = seed

    def to_snapshot(self, payload: SourcePayload) -> DatasetSnapshot:
        """Load a CSV ``SourcePayload`` into a ``DatasetSnapshot``.

        ``payload.metadata`` is intentionally not merged into top-level
        ``snapshot.source_metadata`` to protect M1-owned metadata keys and avoid
        passing unvalidated connector metadata into downstream profiling.
        """
        if not isinstance(payload, SourcePayload):
            raise TypeError("payload must be a SourcePayload.")

        if payload.format_name not in self.supported_formats:
            raise AdapterError(
                f"CsvDatasetAdapter only supports formats "
                f"{self.supported_formats!r}, got {payload.format_name!r}."
            )

        snapshot = load_csv(
            payload.handle,
            source_name=payload.source_name,
            encoding=self._encoding,
            delimiter=self._delimiter,
            max_file_bytes=self._max_file_bytes,
            max_rows=self._max_rows,
            max_columns=self._max_columns,
            max_cells=self._max_cells,
            max_field_size=self._max_field_size,
            seed=self._seed,
        )

        # Build a new metadata dict so neither snapshot nor payload metadata is mutated.
        source_metadata = {
            **snapshot.source_metadata,
            "adapter_name": self.adapter_name,
            "connector_type": payload.connector_type,
        }

        return DatasetSnapshot(
            tables=snapshot.tables,
            primary_table=snapshot.primary_table,
            source_metadata=source_metadata,
            sha256=snapshot.sha256,
            sampling_metadata=snapshot.sampling_metadata,
        )
