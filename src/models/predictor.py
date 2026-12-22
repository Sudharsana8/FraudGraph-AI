from __future__ import annotations

import numbers
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CLASS_LABELS,
    DEFAULT_THRESHOLD,
    ILLICIT_CLASS,
    LICIT_CLASS,
    MODEL_PATH,
)
from src.features.schema import get_feature_names, validate_features
from src.models.bundle import ModelBundle


def load_model(model_path: Path | str = MODEL_PATH):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    model = joblib.load(path)

    for attribute in ("predict_proba", "classes_", "n_features_in_"):
        if not hasattr(model, attribute):
            raise ValueError(
                f"Loaded object is not a fitted probabilistic classifier "
                f"(missing {attribute}): {type(model).__name__}"
            )

    get_feature_names(model)

    classes = list(model.classes_)
    if ILLICIT_CLASS not in classes or LICIT_CLASS not in classes:
        raise ValueError(
            f"Model classes {classes} do not include both {ILLICIT_CLASS} and {LICIT_CLASS}."
        )

    return model


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise TypeError("threshold must be a real number between 0 and 1.")

    value = float(threshold)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    return value


def predict_transactions(
    transactions: pd.DataFrame,
    model=None,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    threshold = _validate_threshold(threshold)

    if model is None:
        model = load_model()

    feature_names = get_feature_names(model)
    features = validate_features(transactions, feature_names)

    classes = list(model.classes_)
    if ILLICIT_CLASS not in classes:
        raise ValueError(f"Model classes {classes} do not include illicit class {ILLICIT_CLASS}.")
    illicit_index = classes.index(ILLICIT_CLASS)

    probabilities = model.predict_proba(features)
    illicit_probability = probabilities[:, illicit_index]

    predictions = np.where(
        illicit_probability >= threshold,
        ILLICIT_CLASS,
        LICIT_CLASS,
    ).astype(int)
    labels = [CLASS_LABELS[prediction] for prediction in predictions.tolist()]

    return pd.DataFrame(
        {
            "Prediction": predictions,
            "Label": labels,
            "Illicit_Probability": illicit_probability,
        },
        index=features.index,
    )


def predict_with_bundle(
    transactions: pd.DataFrame,
    bundle: ModelBundle,
    model=None,
    threshold: float | None = None,
) -> pd.DataFrame:
    if not isinstance(bundle, ModelBundle):
        raise TypeError("bundle must be a ModelBundle instance.")

    if threshold is None:
        threshold_value = _validate_threshold(bundle.default_threshold)
    else:
        threshold_value = _validate_threshold(threshold)

    if model is None:
        model = bundle.load_estimator()
    else:
        bundle.validate_estimator(model)

    feature_names = bundle.resolve_feature_names(model)
    features = validate_features(
        transactions,
        feature_names,
        optional_columns=bundle.optional_columns,
    )

    positive_index = bundle.class_index(model, bundle.positive_class)
    probabilities = model.predict_proba(features)
    positive_probability = probabilities[:, positive_index]

    positive_class = bundle.positive_class
    negative_class = bundle.negative_class
    if isinstance(positive_class, int) and isinstance(negative_class, int):
        predictions = np.where(
            positive_probability >= threshold_value,
            positive_class,
            negative_class,
        ).astype(int)
        labels = [bundle.class_labels[int(pred)] for pred in predictions.tolist()]
    else:
        predictions = np.where(
            positive_probability >= threshold_value,
            positive_class,
            negative_class,
        ).astype(object)
        labels = [bundle.class_labels[pred] for pred in predictions.tolist()]

    return pd.DataFrame(
        {
            "Prediction": predictions,
            "Label": labels,
            bundle.score_column: positive_probability,
        },
        index=features.index,
    )
