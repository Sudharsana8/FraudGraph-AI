from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.bitcoinheist import (
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    POSITIVE_CLASS,
    RAW_DATA_RELATIVE_PATH,
    TARGET_COLUMN,
    VALIDATION_YEAR,
    map_labels,
    select_features,
    temporal_split,
)

DEFAULT_MODEL_PATH = Path("models/bitcoinheist/bitcoinheist_rf.pkl")
DEFAULT_METRICS_PATH = Path("models/bitcoinheist/metrics.json")
RANDOM_STATE = 42


def load_training_data(raw_path: Path | str | None = None) -> pd.DataFrame:
    """Load only the columns needed for training to keep memory use low."""
    path = (
        PROJECT_ROOT / RAW_DATA_RELATIVE_PATH
        if raw_path is None
        else Path(raw_path)
    )
    if not path.is_file():
        raise FileNotFoundError(f"BitcoinHeist raw data file not found: {path}")

    columns = ["year", LABEL_COLUMN, *FEATURE_COLUMNS]
    frame = pd.read_csv(
        path,
        usecols=columns,
        dtype={"year": "int32", LABEL_COLUMN: "string"},
    )
    target = map_labels(frame[LABEL_COLUMN])
    features = select_features(frame)

    slim = features.copy()
    slim[TARGET_COLUMN] = target.to_numpy(dtype="int64")
    slim["year"] = frame["year"].to_numpy()
    del frame, target, features
    gc.collect()
    return slim


def build_model(random_state: int = RANDOM_STATE) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.1,
        max_iter=200,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.0,
        early_stopping=False,
        class_weight="balanced",
        random_state=random_state,
    )


def train_model(X_train, y_train, random_state: int = RANDOM_STATE):
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")
    missing = [name for name in FEATURE_COLUMNS if name not in X_train.columns]
    if missing:
        raise ValueError(f"X_train is missing feature columns: {missing}.")
    y = np.asarray(y_train, dtype="int64")
    if y.ndim != 1 or len(y) != len(X_train):
        raise ValueError("y_train must be a 1D array with one value per row.")
    model = build_model(random_state=random_state)
    model.fit(X_train.loc[:, list(FEATURE_COLUMNS)], y)
    return model


def positive_probabilities(model, X) -> np.ndarray:
    classes = list(model.classes_)
    if POSITIVE_CLASS not in classes:
        raise ValueError(f"Model classes {classes} do not contain {POSITIVE_CLASS}.")
    index = classes.index(POSITIVE_CLASS)
    return np.asarray(model.predict_proba(X)[:, index], dtype="float64")


def select_threshold(y_true, probabilities) -> float:
    """Pick the threshold with the best F1 on validation data only."""
    y = np.asarray(y_true, dtype="int64")
    probs = np.asarray(probabilities, dtype="float64")
    if y.ndim != 1 or probs.ndim != 1 or y.shape != probs.shape:
        raise ValueError("y_true and probabilities must be 1D arrays of equal length.")
    if len(y) == 0:
        raise ValueError("y_true must not be empty.")
    if not bool(np.isfinite(probs).all()):
        raise ValueError("probabilities must be finite.")
    if len(np.unique(y)) != 2:
        raise ValueError("y_true must contain both classes.")

    precision, recall, thresholds = precision_recall_curve(y, probs)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.zeros_like(denominator)
    mask = denominator > 0
    f1[mask] = (
        2.0 * precision[:-1][mask] * recall[:-1][mask] / denominator[mask]
    )
    best_index = int(
        np.lexsort((thresholds, precision[:-1], f1))[-1]
    )
    return float(thresholds[best_index])


def evaluate_predictions(y_true, probabilities, threshold: float) -> dict:
    if isinstance(threshold, bool) or not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    y = np.asarray(y_true, dtype="int64")
    probs = np.asarray(probabilities, dtype="float64")
    predictions = (probs >= float(threshold)).astype("int64")
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "rows": int(len(y)),
        "positive_rows": int(y.sum()),
        "threshold": float(threshold),
        "precision": float(
            precision_score(y, predictions, pos_label=1, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, pos_label=1, zero_division=0)
        ),
        "f1": float(f1_score(y, predictions, pos_label=1, zero_division=0)),
        "pr_auc": float(average_precision_score(y, probs)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def get_peak_working_set_mb() -> float | None:
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        return None
    return None


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(
        description="Train the BitcoinHeist baseline model on the temporal splits."
    )
    parser.add_argument("--raw-path", default=None)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--metrics-path", default=str(DEFAULT_METRICS_PATH))
    args = parser.parse_args(argv)

    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    metrics_path = Path(args.metrics_path)
    if not metrics_path.is_absolute():
        metrics_path = PROJECT_ROOT / metrics_path

    total_start = time.perf_counter()
    data_start = time.perf_counter()
    data = load_training_data(args.raw_path)
    splits = temporal_split(data)
    del data
    gc.collect()
    load_seconds = round(time.perf_counter() - data_start, 3)

    x_train = splits["train"].loc[:, list(FEATURE_COLUMNS)]
    y_train = splits["train"][TARGET_COLUMN].to_numpy(dtype="int64")
    x_val = splits["validation"].loc[:, list(FEATURE_COLUMNS)]
    y_val = splits["validation"][TARGET_COLUMN].to_numpy(dtype="int64")
    x_test = splits["test"].loc[:, list(FEATURE_COLUMNS)]
    y_test = splits["test"][TARGET_COLUMN].to_numpy(dtype="int64")

    fit_start = time.perf_counter()
    model = train_model(x_train, y_train, random_state=RANDOM_STATE)
    fit_seconds = round(time.perf_counter() - fit_start, 3)

    val_probabilities = positive_probabilities(model, x_val)
    threshold = select_threshold(y_val, val_probabilities)
    validation_metrics = evaluate_predictions(y_val, val_probabilities, threshold)

    test_probabilities = positive_probabilities(model, x_test)
    test_metrics = evaluate_predictions(y_test, test_probabilities, threshold)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    total_seconds = round(time.perf_counter() - total_start, 3)
    result = {
        "dataset_id": "bitcoinheist",
        "model_type": type(model).__name__,
        "model_params": {
            "learning_rate": 0.1,
            "max_iter": 200,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 0.0,
            "early_stopping": False,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
        },
        "feature_names": list(FEATURE_COLUMNS),
        "n_features": len(FEATURE_COLUMNS),
        "seed": RANDOM_STATE,
        "splits": {
            "train": {
                "years": f"{int(splits['train']['year'].min())}-{int(splits['train']['year'].max())}",
                "rows": int(len(splits["train"])),
                "positive_rows": int(y_train.sum()),
            },
            "validation": {
                "years": str(VALIDATION_YEAR),
                "rows": int(len(splits["validation"])),
                "positive_rows": int(y_val.sum()),
            },
            "test": {
                "years": f"{int(splits['test']['year'].min())}-{int(splits['test']['year'].max())}",
                "rows": int(len(splits["test"])),
                "positive_rows": int(y_test.sum()),
            },
        },
        "threshold": threshold,
        "threshold_selected_on": "validation",
        "threshold_metric": "f1",
        "validation": validation_metrics,
        "test": test_metrics,
        "duration_seconds": {
            "data_load_and_split": load_seconds,
            "model_fit": fit_seconds,
            "total": total_seconds,
        },
        "peak_working_set_mb": get_peak_working_set_mb(),
        "model_path": str(model_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
