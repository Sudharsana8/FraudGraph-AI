from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd

from src.datasets.snapshot import DatasetSnapshot

__all__ = ["profile_snapshot"]

_LABEL_NAME_TOKENS = {
    "label",
    "labels",
    "target",
    "targets",
    "class",
    "classes",
    "outcome",
}
_LABEL_NAME_HINTS = {
    "y",
    "fraud",
    "is_fraud",
    "ransomware",
    "is_ransomware",
    "illicit",
    "is_illicit",
}
_NUMERIC_TEXT_PATTERN = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
)
_INTEGER_TEXT_PATTERN = re.compile(r"[+-]?\d+")
_MAX_SAFE_INTEGER = (2**53) - 1
_MISSING_KEY = object()


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(result, bool):
        return result
    if not hasattr(result, "__len__") and hasattr(result, "item"):
        try:
            return bool(result.item())
        except (TypeError, ValueError):
            return False
    return False


def _unique_key(value: Any) -> Any:
    if isinstance(value, dict):
        return (
            "dict",
            frozenset(
                (_unique_key(key), _unique_key(item))
                for key, item in value.items()
            ),
        )
    if isinstance(value, list):
        return ("list", tuple(_unique_key(item) for item in value))
    if isinstance(value, tuple):
        return ("tuple", tuple(_unique_key(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return ("set", frozenset(_unique_key(item) for item in value))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return ("bytes", bytes(value))
    try:
        hash(value)
    except TypeError:
        return ("repr", type(value).__qualname__, repr(value))
    return ("value", value)


def _has_leading_zero(text: str) -> bool:
    unsigned = text.lstrip("+-")
    mantissa = re.split(r"[eE]", unsigned, maxsplit=1)[0]
    integer_part = mantissa.split(".", maxsplit=1)[0]
    return len(integer_part) > 1 and integer_part.startswith("0")


def _integer_text_within_safe_range(text: str) -> bool:
    digits = text.lstrip("+-")
    max_digits = str(_MAX_SAFE_INTEGER)
    if len(digits) != len(max_digits):
        return len(digits) < len(max_digits)
    return digits <= max_digits


def _safe_finite_float(number: float) -> float | None:
    if not math.isfinite(number):
        return None
    if number.is_integer() and abs(number) > _MAX_SAFE_INTEGER:
        return None
    return number


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        if abs(value) > _MAX_SAFE_INTEGER:
            return None
        return float(value)
    if isinstance(value, float):
        return _safe_finite_float(value)
    if isinstance(value, str):
        text = value.strip()
        if not _NUMERIC_TEXT_PATTERN.fullmatch(text):
            return None
        if _has_leading_zero(text):
            return None
        if _INTEGER_TEXT_PATTERN.fullmatch(text):
            if not _integer_text_within_safe_range(text):
                return None
            return float(text)
        try:
            number = float(text)
        except (OverflowError, ValueError):
            return None
        return _safe_finite_float(number)
    return None


def _numeric_statistics(numbers: list[float]) -> dict[str, Any] | None:
    if not numbers:
        return None
    ordered = sorted(numbers)
    count = len(ordered)
    midpoint = count // 2
    if count % 2:
        median = ordered[midpoint]
    else:
        median = (ordered[midpoint - 1] + ordered[midpoint]) / 2
    try:
        mean = math.fsum(ordered) / count
        variance = math.fsum((value - mean) ** 2 for value in ordered) / count
        std_dev = math.sqrt(variance)
    except (OverflowError, ValueError):
        return None
    statistics = {
        "count": count,
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
        "mean": float(mean),
        "median": float(median),
        "std_dev": float(std_dev),
    }
    if not all(
        math.isfinite(value)
        for key, value in statistics.items()
        if key != "count"
    ):
        return None
    return statistics


def _json_safe(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(
            (_json_safe(item) for item in value),
            key=repr,
        )
    if hasattr(value, "item"):
        try:
            item = value.item()
        except (TypeError, ValueError):
            pass
        else:
            if item is not value:
                return _json_safe(item)
    return str(value)


def _profile_column(series: pd.Series, name: Any) -> dict[str, Any]:
    missing_count = 0
    empty_count = 0
    unique_keys: set[Any] = set()
    numeric_values: list[float] = []
    numeric_possible = True

    for value in series.tolist():
        if _is_missing(value):
            missing_count += 1
            continue
        is_empty = isinstance(value, str) and value == ""
        if is_empty:
            empty_count += 1
        unique_keys.add(_unique_key(value))
        if numeric_possible and not is_empty:
            number = _finite_number(value)
            if number is None:
                numeric_possible = False
                numeric_values.clear()
            else:
                numeric_values.append(number)

    return {
        "name": _json_safe(name),
        "dtype": str(series.dtype),
        "missing_count": int(missing_count),
        "empty_count": int(empty_count),
        "unique_value_count": int(len(unique_keys)),
        "numeric_statistics": (
            _numeric_statistics(numeric_values)
            if numeric_possible and numeric_values
            else None
        ),
    }


def _duplicate_row_count(frame: pd.DataFrame) -> int:
    try:
        return int(frame.duplicated(keep="first").sum())
    except (TypeError, ValueError):
        seen: set[tuple[Any, ...]] = set()
        duplicate_count = 0
        for row in frame.itertuples(index=False, name=None):
            key = tuple(
                _MISSING_KEY if _is_missing(value) else _unique_key(value)
                for value in row
            )
            if key in seen:
                duplicate_count += 1
            else:
                seen.add(key)
        return duplicate_count


def _target_column_suggestions(columns: list[Any]) -> list[dict[str, Any]]:
    suggestions = []
    for name in columns:
        if not isinstance(name, str):
            continue
        normalized = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
        if not normalized:
            continue
        tokens = set(normalized.split("_"))
        matched_tokens = sorted(tokens & _LABEL_NAME_TOKENS)
        reasons = []
        if matched_tokens:
            reasons.append(
                "Column name contains a common label/target keyword: "
                + ", ".join(matched_tokens)
            )
        if normalized in _LABEL_NAME_HINTS:
            reasons.append(
                "Column name matches a common label or target naming pattern."
            )
        if not reasons:
            continue
        suggestions.append(
            {
                "column": name,
                "reasons": reasons,
                "confirmed": False,
            }
        )
    return suggestions


def _sampling_summary(
    sampling_metadata: dict[str, Any], row_count: int
) -> tuple[str, int | None, dict[str, Any]]:
    safe_metadata = _json_safe(sampling_metadata)
    if not isinstance(safe_metadata, dict):
        safe_metadata = {}
    sampled = safe_metadata.get("sampled")
    source_rows = safe_metadata.get("source_rows")
    if isinstance(source_rows, bool) or not isinstance(source_rows, int):
        source_rows = None
    if not isinstance(sampled, bool):
        loaded_rows = safe_metadata.get("loaded_rows")
        if (
            isinstance(loaded_rows, int)
            and not isinstance(loaded_rows, bool)
            and source_rows is not None
        ):
            sampled = source_rows > loaded_rows
        elif source_rows is not None:
            sampled = source_rows > row_count
        else:
            sampled = None
    if sampled is True:
        scope = "sampled"
    elif sampled is False:
        scope = "full_source"
    else:
        scope = "unknown"
    return scope, source_rows, safe_metadata


def _profile_table(
    frame: pd.DataFrame, sampling_metadata: dict[str, Any]
) -> dict[str, Any]:
    row_count = int(frame.shape[0])
    column_count = int(frame.shape[1])
    columns = [
        _profile_column(frame.iloc[:, index], frame.columns[index])
        for index in range(column_count)
    ]
    scope, source_row_count, safe_sampling = _sampling_summary(
        sampling_metadata, row_count
    )
    duplicate_row_count = _duplicate_row_count(frame)
    return {
        "row_count": row_count,
        "column_count": column_count,
        "duplicate_row_count": duplicate_row_count,
        "unique_row_count": row_count - duplicate_row_count,
        "statistics_scope": scope,
        "source_row_count": source_row_count,
        "sampling_metadata": safe_sampling,
        "columns": columns,
        "target_column_suggestions": _target_column_suggestions(
            list(frame.columns)
        ),
    }


def profile_snapshot(snapshot: DatasetSnapshot) -> dict[str, Any]:
    """Return a JSON-safe profile for every table in a dataset snapshot."""
    if not isinstance(snapshot, DatasetSnapshot):
        raise TypeError("snapshot must be a DatasetSnapshot.")

    tables = {
        table_name: _profile_table(
            frame,
            snapshot.sampling_metadata.get(table_name, {}),
        )
        for table_name, frame in snapshot.tables.items()
    }
    return {
        "primary_table": snapshot.primary_table,
        "sha256": snapshot.sha256,
        "source_metadata": _json_safe(snapshot.source_metadata),
        "tables": tables,
        "target_column_suggestion_note": (
            "Target column suggestions are heuristic possibilities only "
            "and are not confirmed labels."
        ),
    }
