from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True, eq=False)
class DatasetSnapshot:
    tables: dict[str, pd.DataFrame]
    primary_table: str
    source_metadata: dict[str, Any]
    sha256: str
    sampling_metadata: dict[str, dict[str, Any]]
    __hash__ = None

    def __post_init__(self) -> None:
        if not isinstance(self.tables, dict):
            raise TypeError("tables must be a dictionary.")
        if not self.tables:
            raise ValueError("tables must contain at least one table.")

        for name, table in self.tables.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Table names must be non-empty strings.")
            if not isinstance(table, pd.DataFrame):
                raise TypeError(
                    f"Table {name!r} must be a pandas DataFrame."
                )

        if not isinstance(self.primary_table, str) or not self.primary_table.strip():
            raise ValueError("primary_table must be a non-empty string.")
        if self.primary_table not in self.tables:
            raise ValueError(
                f"primary_table {self.primary_table!r} is not in tables."
            )

        if not isinstance(self.source_metadata, dict):
            raise TypeError("source_metadata must be a dictionary.")
        if not isinstance(self.sampling_metadata, dict):
            raise TypeError("sampling_metadata must be a dictionary.")

        for name in self.tables:
            if name not in self.sampling_metadata:
                raise ValueError(
                    f"Missing sampling metadata for table {name!r}."
                )
            if not isinstance(self.sampling_metadata[name], dict):
                raise TypeError(
                    f"Sampling metadata for table {name!r} must be a dictionary."
                )

        if not isinstance(self.sha256, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", self.sha256
        ):
            raise ValueError(
                "sha256 must be a 64-character hexadecimal string."
            )
