from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_integer_dtype,
    is_numeric_dtype,
    is_string_dtype,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_RELATIVE_PATH = Path("data/raw/bitcoinheist/BitcoinHeistData.csv")

EXPECTED_COLUMNS = (
    "address",
    "year",
    "day",
    "length",
    "weight",
    "count",
    "looped",
    "neighbors",
    "income",
    "label",
)
ID_COLUMN = "address"
TIME_COLUMNS = ("year", "day")
LABEL_COLUMN = "label"
FEATURE_COLUMNS = ("length", "weight", "count", "looped", "neighbors", "income")
TARGET_COLUMN = "is_ransomware"
WHITE_LABEL = "white"

POSITIVE_CLASS = 1
NEGATIVE_CLASS = 0
CLASS_LABELS = {
    POSITIVE_CLASS: "Ransomware-associated",
    NEGATIVE_CLASS: "Not labelled as ransomware",
}

MIN_YEAR = 2011
MAX_YEAR = 2018
MIN_DAY = 1
MAX_DAY = 365

# Chosen after inspecting the positive count per year. 2018 has only 3 positives,
# so 2017-2018 are combined into the test split.
TRAIN_MAX_YEAR = 2015
VALIDATION_YEAR = 2016
TEST_MIN_YEAR = 2017


class BitcoinHeistDataError(ValueError):
    """Raised when BitcoinHeist data fails validation."""


def _check_frame(data: pd.DataFrame) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(data).__name__}.")
    if data.empty:
        raise BitcoinHeistDataError("Input contains no rows.")
    duplicated = data.columns[data.columns.duplicated()].tolist()
    if duplicated:
        raise BitcoinHeistDataError(
            f"Input contains duplicate column names: {duplicated}."
        )


def _validate_string_column(series: pd.Series, name: str) -> None:
    if is_bool_dtype(series.dtype) or is_numeric_dtype(series.dtype):
        raise BitcoinHeistDataError(f"Column {name!r} must contain strings.")
    if not (is_string_dtype(series.dtype) or series.dtype == object):
        raise BitcoinHeistDataError(f"Column {name!r} must contain strings.")
    text = series.astype("string").str.strip()
    if bool(text.eq("").fillna(True).any()):
        raise BitcoinHeistDataError(f"Column {name!r} contains blank values.")


def validate_raw_data(data: pd.DataFrame) -> None:
    """Validate the raw UCI BitcoinHeist table without changing it."""
    _check_frame(data)

    missing = [name for name in EXPECTED_COLUMNS if name not in data.columns]
    unknown = [name for name in data.columns if name not in EXPECTED_COLUMNS]
    if missing or unknown:
        problems = []
        if missing:
            problems.append(f"missing columns: {missing}")
        if unknown:
            problems.append(f"unknown columns: {unknown}")
        raise BitcoinHeistDataError(
            "Invalid BitcoinHeist columns (" + "; ".join(problems) + ")."
        )

    null_columns = [name for name in data.columns if bool(data[name].isna().any())]
    if null_columns:
        raise BitcoinHeistDataError(
            f"Missing values found in columns: {null_columns}."
        )

    _validate_string_column(data[ID_COLUMN], ID_COLUMN)

    for column in TIME_COLUMNS:
        series = data[column]
        if is_bool_dtype(series.dtype) or not is_integer_dtype(series.dtype):
            raise BitcoinHeistDataError(f"Column {column!r} must contain integers.")
    if not bool(data["year"].between(MIN_YEAR, MAX_YEAR).all()):
        raise BitcoinHeistDataError(
            f"Column 'year' must be between {MIN_YEAR} and {MAX_YEAR}."
        )
    if not bool(data["day"].between(MIN_DAY, MAX_DAY).all()):
        raise BitcoinHeistDataError(
            f"Column 'day' must be between {MIN_DAY} and {MAX_DAY}."
        )

    for column in FEATURE_COLUMNS:
        series = data[column]
        if is_bool_dtype(series.dtype) or not is_numeric_dtype(series.dtype):
            raise BitcoinHeistDataError(f"Column {column!r} must be numeric.")
        values = series.to_numpy(dtype="float64")
        if not bool(np.isfinite(values).all()):
            raise BitcoinHeistDataError(
                f"Column {column!r} contains NaN or infinite values."
            )
        if bool((values < 0).any()):
            raise BitcoinHeistDataError(
                f"Column {column!r} contains negative values."
            )

    _validate_string_column(data[LABEL_COLUMN], LABEL_COLUMN)

    if bool(data.duplicated(subset=[ID_COLUMN, "year", "day"]).any()):
        raise BitcoinHeistDataError("Duplicate (address, year, day) rows found.")


def resolve_raw_data_path(path: Path | str | None = None) -> Path:
    resolved = PROJECT_ROOT / RAW_DATA_RELATIVE_PATH if path is None else Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"BitcoinHeist raw data file not found: {resolved}")
    return resolved


def load_raw_data(path: Path | str | None = None) -> pd.DataFrame:
    """Load and validate the raw UCI BitcoinHeist CSV."""
    resolved = resolve_raw_data_path(path)
    data = pd.read_csv(resolved, dtype={ID_COLUMN: "string"})
    validate_raw_data(data)
    return data


def map_labels(labels: pd.Series) -> pd.Series:
    """Map raw labels to 1 (ransomware family) and 0 (white)."""
    if not isinstance(labels, pd.Series):
        raise TypeError("labels must be a pandas Series.")
    if labels.empty:
        raise BitcoinHeistDataError("labels contains no values.")
    if bool(labels.isna().any()):
        raise BitcoinHeistDataError("labels contains missing values.")
    if is_bool_dtype(labels.dtype) or is_numeric_dtype(labels.dtype):
        raise BitcoinHeistDataError("labels must contain strings.")
    text = labels.astype("string").str.strip()
    if bool(text.eq("").fillna(True).any()):
        raise BitcoinHeistDataError("labels contains blank values.")
    is_white = text.str.lower().eq(WHITE_LABEL).fillna(False)
    mapped = np.where(is_white, NEGATIVE_CLASS, POSITIVE_CLASS).astype("int64")
    return pd.Series(mapped, index=labels.index, name=TARGET_COLUMN)


def add_target(data: pd.DataFrame) -> pd.DataFrame:
    """Validate raw data and add the binary target column."""
    validate_raw_data(data)
    result = data.copy()
    result[TARGET_COLUMN] = map_labels(data[LABEL_COLUMN])
    return result


def select_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return only the six numeric model features, as float64."""
    _check_frame(data)
    missing = [name for name in FEATURE_COLUMNS if name not in data.columns]
    if missing:
        raise BitcoinHeistDataError(f"Missing feature columns: {missing}.")
    selected = data.loc[:, list(FEATURE_COLUMNS)].copy()
    for column in FEATURE_COLUMNS:
        series = selected[column]
        if is_bool_dtype(series.dtype) or not is_numeric_dtype(series.dtype):
            raise BitcoinHeistDataError(f"Column {column!r} must be numeric.")
        values = series.to_numpy(dtype="float64")
        if not bool(np.isfinite(values).all()):
            raise BitcoinHeistDataError(
                f"Column {column!r} contains NaN or infinite values."
            )
        if bool((values < 0).any()):
            raise BitcoinHeistDataError(
                f"Column {column!r} contains negative values."
            )
    return selected.astype("float64")


def temporal_split(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split rows by year into past train, validation and future test sets."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(data).__name__}.")
    if data.empty:
        raise BitcoinHeistDataError("Input contains no rows.")
    if "year" not in data.columns:
        raise BitcoinHeistDataError("Input must contain a 'year' column.")
    year = data["year"]
    if is_bool_dtype(year.dtype) or not is_integer_dtype(year.dtype):
        raise BitcoinHeistDataError("Column 'year' must contain integers.")
    if not bool(year.between(MIN_YEAR, MAX_YEAR).all()):
        raise BitcoinHeistDataError(
            f"Column 'year' must be between {MIN_YEAR} and {MAX_YEAR}."
        )

    splits = {
        "train": data.loc[year <= TRAIN_MAX_YEAR].copy(),
        "validation": data.loc[year == VALIDATION_YEAR].copy(),
        "test": data.loc[year >= TEST_MIN_YEAR].copy(),
    }
    for name, frame in splits.items():
        if frame.empty:
            raise BitcoinHeistDataError(f"Temporal split {name!r} is empty.")
    if not (
        splits["train"]["year"].max()
        < splits["validation"]["year"].min()
        <= splits["validation"]["year"].max()
        < splits["test"]["year"].min()
    ):
        raise BitcoinHeistDataError("Temporal split ordering is invalid.")
    return splits


def split_address_overlap(
    splits: Mapping[str, pd.DataFrame],
) -> dict[str, object]:
    """Count addresses and rows that appear in more than one split."""
    if not isinstance(splits, Mapping) or not splits:
        raise BitcoinHeistDataError("splits must be a non-empty mapping.")
    names = list(splits.keys())
    address_sets: dict[str, set[str]] = {}
    for name in names:
        frame = splits[name]
        if not isinstance(frame, pd.DataFrame) or ID_COLUMN not in frame.columns:
            raise BitcoinHeistDataError(
                f"Split {name!r} must be a DataFrame with an 'address' column."
            )
        address_sets[name] = set(frame[ID_COLUMN].astype("string").dropna())

    pairwise: dict[str, int] = {}
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            pairwise[f"{left}__{right}"] = len(
                address_sets[left] & address_sets[right]
            )

    split_count: dict[str, int] = {}
    for addresses in address_sets.values():
        for address in addresses:
            split_count[address] = split_count.get(address, 0) + 1
    multi = {address for address, count in split_count.items() if count > 1}

    multi_rows = 0
    multi_positive_rows = 0
    for frame in splits.values():
        mask = frame[ID_COLUMN].astype("string").isin(multi)
        multi_rows += int(mask.sum())
        if TARGET_COLUMN in frame.columns:
            multi_positive_rows += int(frame.loc[mask, TARGET_COLUMN].sum())
        elif LABEL_COLUMN in frame.columns:
            labels = frame.loc[mask, LABEL_COLUMN].astype("string").str.strip()
            multi_positive_rows += int(labels.str.lower().ne(WHITE_LABEL).sum())

    return {
        "pairwise": pairwise,
        "multi_split_addresses": len(multi),
        "multi_split_rows": multi_rows,
        "multi_split_positive_rows": multi_positive_rows,
    }
