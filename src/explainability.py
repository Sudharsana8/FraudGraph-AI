from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.features.schema import validate_features
from src.models.bundle import ModelBundle


class ShapUnavailableError(RuntimeError):
    """Raised when SHAP explanations cannot be produced."""


EXPLANATION_SCALES: dict[str, dict[str, str]] = {
    "elliptic": {
        "kind": "probability",
        "label": "Probability scale",
        "unit": "probability points",
        "description": (
            "Elliptic SHAP values are on the probability scale. The base value plus "
            "all feature contributions equals the predicted illicit probability for "
            "class 1 (Illicit)."
        ),
        "equation": "Base value + sum of feature contributions = predicted probability.",
        "raw_score_label": "Probability score",
    },
    "bitcoinheist": {
        "kind": "log-odds",
        "label": "Log-odds scale",
        "unit": "log-odds",
        "description": (
            "BitcoinHeist SHAP values are on the log-odds scale. The base value plus "
            "all feature contributions equals a log-odds value. Apply the logistic "
            "function to get the ransomware probability for class 1 "
            "(Ransomware-associated). Do not compare these values directly with "
            "Elliptic SHAP values."
        ),
        "equation": (
            "Base value + sum of feature contributions = log-odds; "
            "logistic(log-odds) = predicted probability."
        ),
        "raw_score_label": "Log-odds score",
    },
}

_GENERIC_SCALE: dict[str, str] = {
    "kind": "model-output",
    "label": "Model-output scale",
    "unit": "model output units",
    "description": (
        "SHAP values follow the model-output scale for this dataset. Do not compare "
        "these values directly with another dataset's SHAP values."
    ),
    "equation": "Base value + sum of feature contributions = model output.",
    "raw_score_label": "Model output score",
}

SHAP_SAMPLE_LIMITS: dict[str, int] = {
    "elliptic": 50,
    "bitcoinheist": 200,
}
DEFAULT_SHAP_SAMPLE_LIMIT = 100

# Cache keyed by id(model). The cache keeps a strong reference to the model so the
# same id cannot be reused while the cached explainer is alive.
_EXPLAINER_CACHE: dict[int, tuple[Any, str, Any, int]] = {}


def explanation_scale(dataset_id: str) -> dict[str, str]:
    return dict(EXPLANATION_SCALES.get(dataset_id, _GENERIC_SCALE))


def shap_sample_limit(dataset_id: str) -> int:
    return int(SHAP_SAMPLE_LIMITS.get(dataset_id, DEFAULT_SHAP_SAMPLE_LIMIT))


@dataclass(frozen=True)
class RowExplanation:
    dataset_id: str
    row_position: int
    base_value: float
    raw_score: float
    predicted_probability: float | None
    scale: Mapping[str, str]
    positive_label: str
    contributions: pd.DataFrame

    @property
    def scale_kind(self) -> str:
        return self.scale["kind"]

    @property
    def scale_label(self) -> str:
        return self.scale["label"]

    @property
    def feature_count(self) -> int:
        return len(self.contributions)


@dataclass(frozen=True)
class GlobalExplanation:
    dataset_id: str
    base_value: float
    scale: Mapping[str, str]
    sampled_rows: int
    total_rows: int
    sample_limit: int
    importance: pd.DataFrame

    @property
    def scale_kind(self) -> str:
        return self.scale["kind"]

    @property
    def scale_label(self) -> str:
        return self.scale["label"]


def _load_shap():
    try:
        import shap
    except Exception as exc:  # pragma: no cover - depends on the local environment
        raise ShapUnavailableError(
            "SHAP is not installed or could not be imported. Install it with "
            "`pip install shap` to enable explanations."
        ) from exc
    return shap


def clear_explainer_cache() -> None:
    _EXPLAINER_CACHE.clear()


def get_explainer(model, bundle: ModelBundle):
    if not isinstance(bundle, ModelBundle):
        raise TypeError("bundle must be a ModelBundle instance.")

    key = id(model)
    cached = _EXPLAINER_CACHE.get(key)
    if cached is not None and cached[0] is model and cached[1] == bundle.dataset_id:
        return cached[2], cached[3]

    try:
        shap = _load_shap()
    except ShapUnavailableError:
        raise
    except Exception as exc:
        raise ShapUnavailableError(
            "SHAP could not be imported. Predictions are unaffected."
        ) from exc

    try:
        explainer = shap.TreeExplainer(model)
        positive_index = bundle.class_index(model, bundle.positive_class)
    except Exception as exc:
        raise ShapUnavailableError(
            f"SHAP TreeExplainer could not explain {type(model).__name__}: {exc}"
        ) from exc

    if len(_EXPLAINER_CACHE) >= 8:
        _EXPLAINER_CACHE.clear()
    _EXPLAINER_CACHE[key] = (model, bundle.dataset_id, explainer, positive_index)
    return explainer, positive_index


def _as_shap_array(values: Any) -> np.ndarray:
    if isinstance(values, (list, tuple)):
        arrays = [np.asarray(item, dtype=float) for item in values]
        if not arrays:
            raise ValueError("SHAP returned no values.")
        return np.stack(arrays, axis=-1)
    return np.asarray(values, dtype=float)


def _positive_class_values(
    values: Any,
    positive_index: int,
    n_rows: int,
    n_features: int,
) -> np.ndarray:
    array = _as_shap_array(values)
    if array.ndim == 1:
        if n_rows != 1 or array.size != n_features:
            raise ValueError(
                "SHAP returned an unexpected one-dimensional value array."
            )
        array = array.reshape(1, n_features)

    if array.ndim == 3:
        if array.shape[2] <= positive_index:
            raise ValueError(
                "SHAP output does not contain the model positive class index."
            )
        positive = array[:, :, positive_index]
    elif array.ndim == 2:
        positive = array
    else:
        raise ValueError(f"SHAP returned an unexpected shape: {array.shape}.")

    if positive.shape != (n_rows, n_features):
        raise ValueError(
            "SHAP returned shape "
            f"{positive.shape}, expected {(n_rows, n_features)}."
        )
    if not np.all(np.isfinite(positive)):
        raise ValueError("SHAP returned non-finite values.")
    return positive


def _extract_base_value(explainer, positive_index: int) -> float:
    raw = getattr(explainer, "expected_value", None)
    if raw is None:
        raise ShapUnavailableError("SHAP explainer did not expose a base value.")

    array = np.asarray(raw, dtype=float)
    if array.ndim == 0:
        value = float(array)
    else:
        flat = array.reshape(-1)
        if flat.size == 1:
            value = float(flat[0])
        elif positive_index < flat.size:
            value = float(flat[positive_index])
        else:
            raise ShapUnavailableError(
                "SHAP base value does not contain the positive class index."
            )

    if not math.isfinite(value):
        raise ShapUnavailableError("SHAP base value is not finite.")
    return value


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def _convert_raw_score(value: float, scale: Mapping[str, str]) -> float | None:
    kind = scale["kind"]
    if kind == "probability":
        return float(value)
    if kind == "log-odds":
        return float(_sigmoid(value))
    return None


def _validated_features(
    features: pd.DataFrame,
    bundle: ModelBundle,
    model,
) -> tuple[list[str], pd.DataFrame]:
    feature_names = bundle.resolve_feature_names(model)
    validated = validate_features(
        features,
        feature_names,
        optional_columns=bundle.optional_columns,
    )
    return feature_names, validated


def explain_prediction(
    model,
    bundle: ModelBundle,
    features: pd.DataFrame,
    row_position: int = 0,
) -> RowExplanation:
    if isinstance(row_position, bool) or not isinstance(row_position, (int, np.integer)):
        raise TypeError("row_position must be an integer.")
    position = int(row_position)
    if not isinstance(features, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(features).__name__}.")

    feature_names, validated = _validated_features(features, bundle, model)
    if position < 0 or position >= len(validated):
        raise IndexError(
            f"row_position {position} is outside the {len(validated)} available rows."
        )

    explainer, positive_index = get_explainer(model, bundle)
    row_frame = validated.iloc[[position]][feature_names]
    try:
        values = explainer.shap_values(row_frame)
    except Exception as exc:
        raise ShapUnavailableError(
            f"SHAP could not explain this prediction: {exc}"
        ) from exc

    positive_values = _positive_class_values(
        values,
        positive_index,
        1,
        len(feature_names),
    )
    contributions = positive_values[0]
    base_value = _extract_base_value(explainer, positive_index)
    raw_score = base_value + float(np.sum(contributions))
    scale = explanation_scale(bundle.dataset_id)
    predicted_probability = _convert_raw_score(raw_score, scale)
    positive_label = bundle.class_labels[bundle.positive_class]

    order = np.argsort(-np.abs(contributions), kind="mergesort")
    row_values = row_frame.iloc[0].to_numpy(dtype=float)

    def direction(value: float) -> str:
        if abs(value) <= 1e-12:
            return f"No effect on {positive_label}"
        if value > 0:
            return f"Increases {positive_label}"
        return f"Decreases {positive_label}"

    contribution_frame = pd.DataFrame(
        {
            "Feature": [feature_names[index] for index in order],
            "Value": [float(row_values[index]) for index in order],
            "SHAP value": [float(contributions[index]) for index in order],
            "Direction": [direction(float(contributions[index])) for index in order],
        }
    )

    return RowExplanation(
        dataset_id=bundle.dataset_id,
        row_position=position,
        base_value=base_value,
        raw_score=raw_score,
        predicted_probability=predicted_probability,
        scale=scale,
        positive_label=positive_label,
        contributions=contribution_frame,
    )


def _sample_positions(total_rows: int, sample_rows: int) -> np.ndarray:
    if sample_rows >= total_rows:
        return np.arange(total_rows, dtype=int)
    return (np.arange(sample_rows, dtype=int) * total_rows) // sample_rows


def global_feature_importance(
    model,
    bundle: ModelBundle,
    features: pd.DataFrame,
    max_samples: int | None = None,
) -> GlobalExplanation:
    if max_samples is not None:
        if isinstance(max_samples, bool) or not isinstance(
            max_samples, (int, np.integer)
        ):
            raise TypeError("max_samples must be a positive integer or None.")
        sample_limit = int(max_samples)
        if sample_limit <= 0:
            raise ValueError("max_samples must be greater than zero.")
    else:
        sample_limit = shap_sample_limit(bundle.dataset_id)

    if not isinstance(features, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(features).__name__}.")

    feature_names, validated = _validated_features(features, bundle, model)
    total_rows = len(validated)
    sampled_rows = min(sample_limit, total_rows)
    positions = _sample_positions(total_rows, sampled_rows)
    sample = validated.iloc[positions][feature_names]

    explainer, positive_index = get_explainer(model, bundle)
    try:
        values = explainer.shap_values(sample)
    except Exception as exc:
        raise ShapUnavailableError(
            f"SHAP could not compute overall feature importance: {exc}"
        ) from exc

    positive_values = _positive_class_values(
        values,
        positive_index,
        sampled_rows,
        len(feature_names),
    )
    mean_absolute = np.mean(np.abs(positive_values), axis=0)
    base_value = _extract_base_value(explainer, positive_index)
    scale = explanation_scale(bundle.dataset_id)

    order = np.argsort(-mean_absolute, kind="mergesort")
    importance = pd.DataFrame(
        {
            "Feature": [feature_names[index] for index in order],
            "Mean absolute SHAP": [float(mean_absolute[index]) for index in order],
        }
    )

    return GlobalExplanation(
        dataset_id=bundle.dataset_id,
        base_value=base_value,
        scale=scale,
        sampled_rows=sampled_rows,
        total_rows=total_rows,
        sample_limit=sample_limit,
        importance=importance,
    )
