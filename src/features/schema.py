from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from src.config import OPTIONAL_COLUMNS


def get_feature_names(model) -> list[str]:
    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Model does not expose feature_names_in_; the feature schema cannot be derived."
        )

    names = list(model.feature_names_in_)
    if not names or not all(isinstance(name, str) for name in names):
        raise ValueError("Model feature_names_in_ is empty or contains non-string entries.")

    if len(names) != len(set(names)):
        raise ValueError("Model feature_names_in_ contains duplicate names.")

    n_features = getattr(model, "n_features_in_", None)
    if n_features is not None and len(names) != int(n_features):
        raise ValueError(
            f"Model feature_names_in_ has {len(names)} names but n_features_in_ is {n_features}."
        )

    return names


def validate_features(
    data: pd.DataFrame,
    feature_names: Sequence[str],
    optional_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(data).__name__}.")

    if data.empty:
        raise ValueError("Input contains no rows.")

    duplicated = data.columns[data.columns.duplicated()].tolist()
    if duplicated:
        raise ValueError(f"Input contains duplicate column names: {duplicated}.")

    feature_names = list(feature_names)
    required = set(feature_names)
    columns = list(data.columns)

    if optional_columns is None:
        allowed_optional = set(OPTIONAL_COLUMNS)
    else:
        if isinstance(optional_columns, str):
            raise TypeError(
                "optional_columns must be a sequence of column names, not a string."
            )
        allowed_optional = set(optional_columns)

    missing = [name for name in feature_names if name not in columns]
    unknown = [
        column
        for column in columns
        if column not in required and column not in allowed_optional
    ]
    if missing or unknown:
        problems = []
        if missing:
            problems.append(f"missing feature columns: {missing}")
        if unknown:
            problems.append(f"unknown columns: {unknown}")
        raise ValueError("Invalid input columns (" + "; ".join(problems) + ").")

    selected = data.loc[:, feature_names]

    non_numeric = [
        name
        for name in feature_names
        if is_bool_dtype(selected[name].dtype) or not is_numeric_dtype(selected[name].dtype)
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns: {non_numeric}.")

    result = selected.astype("float64")
    values = result.to_numpy()

    invalid_mask = ~np.isfinite(values)
    if invalid_mask.any():
        bad_rows, bad_cols = np.where(invalid_mask)
        bad_columns = [feature_names[index] for index in np.unique(bad_cols)]
        first_row = result.index[bad_rows[0]]
        raise ValueError(
            "Feature values must be finite numbers; found NaN or infinite values in "
            f"columns {bad_columns} (first offending row index: {first_row!r})."
        )

    return result
