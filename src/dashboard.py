from __future__ import annotations

import html
from typing import Any, Mapping

import pandas as pd

from src.datasets.registry import DatasetRegistry
from src.models.bundle import ModelBundle
from src.models.predictor import predict_with_bundle


def _esc(value: Any) -> str:
    return html.escape(str(value))


def format_threshold(value: float) -> str:
    number = float(value)
    if round(number, 2) == number:
        return f"{number:.2f}"
    return f"{number:.4f}"


def preview_features(feature_names: list[str] | tuple[str, ...]) -> str:
    names = list(feature_names)
    if len(names) <= 8:
        return ", ".join(names)
    return f"{names[0]}, {names[1]} … {names[-1]}"


def load_dataset_assets(
    registry: DatasetRegistry, dataset_id: str
) -> tuple[ModelBundle, Any, list[str]]:
    bundle = registry.get_bundle(dataset_id, validate_files=False)
    model = bundle.load_estimator()
    feature_names = bundle.resolve_feature_names(model)
    return bundle, model, feature_names


def build_display_frame(
    evidence: pd.DataFrame,
    predictions: pd.DataFrame,
    bundle: ModelBundle,
) -> pd.DataFrame:
    display = pd.DataFrame(index=predictions.index)
    display["Row"] = predictions.index.to_numpy()

    if bundle.id_column and bundle.id_column in evidence.columns:
        display[bundle.id_column] = evidence[bundle.id_column].astype(str).to_numpy()

    for column in bundle.optional_columns:
        if column == bundle.id_column or column not in evidence.columns:
            continue
        display[f"Source {column}"] = evidence[column].astype(str).to_numpy()

    display["Prediction"] = predictions["Prediction"].to_numpy()
    display["Label"] = predictions["Label"].to_numpy()
    display[bundle.score_column] = predictions[bundle.score_column].to_numpy()
    return display


def score_evidence(
    transactions: pd.DataFrame,
    bundle: ModelBundle,
    model,
    threshold: float | None = None,
) -> tuple[pd.DataFrame, int, int]:
    predictions = predict_with_bundle(
        transactions, bundle, model=model, threshold=threshold
    )
    display = build_display_frame(transactions, predictions, bundle)
    positive_count = int((predictions["Prediction"] == bundle.positive_class).sum())
    return display, positive_count, int(len(display) - positive_count)


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return f"{value:.{digits}f}"


def _count(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        return "—"
    return f"{value:,}"


def _confusion_html(matrix: Any) -> str:
    if not isinstance(matrix, Mapping):
        return "—"
    return (
        f'TP <span class="num">{_count(matrix.get("tp"))}</span> · '
        f'FP <span class="num">{_count(matrix.get("fp"))}</span> · '
        f'FN <span class="num">{_count(matrix.get("fn"))}</span> · '
        f'TN <span class="num">{_count(matrix.get("tn"))}</span>'
    )


def _split_html(metrics: Mapping[str, Any], rows_key: str, positive_key: str, years_key: str) -> str:
    rows = metrics.get(rows_key)
    positive = metrics.get(positive_key)
    if isinstance(rows, bool) or not isinstance(rows, int):
        return "—"
    if isinstance(positive, bool) or not isinstance(positive, int):
        return f'<span class="num">{rows:,}</span> rows · years {_esc(metrics.get(years_key, "—"))}'
    return (
        f'<span class="num">{rows:,}</span> rows · years {_esc(metrics.get(years_key, "—"))} · '
        f'<span class="num">{positive:,}</span> positive / '
        f'<span class="num">{rows - positive:,}</span> negative'
    )


def heldout_metric_rows(bundle: ModelBundle) -> list[tuple[str, str]]:
    metrics = dict(bundle.metrics)
    threshold_text = format_threshold(bundle.default_threshold)
    positive_label = bundle.class_labels[bundle.positive_class]

    if {"fit_rows", "test_pr_auc", "val_pr_auc", "test_accuracy_pct"} <= set(metrics):
        ev = metrics
        return [
            (
                "Test PR-AUC",
                f'<span class="num">{ev["test_pr_auc"]:.4f}</span> · validation PR-AUC '
                f'<span class="num">{ev["val_pr_auc"]:.4f}</span>',
            ),
            (
                "Accuracy",
                f'<span class="num">{ev["test_accuracy_pct"]:.1f}%</span> · '
                f'<span class="num">{ev["tp"] + ev["tn"]:,}</span> of '
                f'<span class="num">{ev["test_rows"]:,}</span> rows correct',
            ),
            (
                f"{positive_label} P / R / F1",
                f'<span class="num">{ev["illicit_precision"]:.2f}</span> / '
                f'<span class="num">{ev["illicit_recall"]:.2f}</span> / '
                f'<span class="num">{ev["illicit_f1"]:.2f}</span> at threshold '
                f"{_esc(threshold_text)}",
            ),
            (
                f"Confusion @ {threshold_text}",
                f'TP <span class="num">{ev["tp"]}</span> · '
                f'FP <span class="num">{ev["fp"]}</span> · '
                f'FN <span class="num">{ev["fn"]}</span> · '
                f'TN <span class="num">{ev["tn"]:,}</span>',
            ),
            (
                "Test split",
                f'<span class="num">{ev["test_rows"]:,}</span> transactions · time steps '
                f'{_esc(ev["test_steps"])} · <span class="num">{ev["tp"] + ev["fn"]}</span> '
                f'illicit / <span class="num">{ev["fp"] + ev["tn"]:,}</span> licit',
            ),
            (
                "Validation split",
                f'<span class="num">{ev["val_rows"]:,}</span> transactions · time steps '
                f'{_esc(ev["val_steps"])}',
            ),
        ]

    if "test_pr_auc" in metrics or "test_precision" in metrics:
        validation_pr_auc = metrics.get("validation_pr_auc", metrics.get("val_pr_auc"))
        rows = [
            (
                "Test PR-AUC",
                f'<span class="num">{_fmt(metrics.get("test_pr_auc"))}</span> · validation PR-AUC '
                f'<span class="num">{_fmt(validation_pr_auc)}</span>',
            ),
            (
                "Test precision / recall / F1",
                f'<span class="num">{_fmt(metrics.get("test_precision"))}</span> / '
                f'<span class="num">{_fmt(metrics.get("test_recall"))}</span> / '
                f'<span class="num">{_fmt(metrics.get("test_f1"))}</span> at threshold '
                f"{_esc(threshold_text)}",
            ),
            (
                "Validation precision / recall / F1",
                f'<span class="num">{_fmt(metrics.get("validation_precision"))}</span> / '
                f'<span class="num">{_fmt(metrics.get("validation_recall"))}</span> / '
                f'<span class="num">{_fmt(metrics.get("validation_f1"))}</span>',
            ),
            (
                f"Test confusion @ {threshold_text}",
                _confusion_html(metrics.get("test_confusion_matrix")),
            ),
            (
                f"Validation confusion @ {threshold_text}",
                _confusion_html(metrics.get("validation_confusion_matrix")),
            ),
            (
                "Test split",
                _split_html(metrics, "test_rows", "test_positive_rows", "test_years"),
            ),
            (
                "Validation split",
                _split_html(
                    metrics,
                    "validation_rows",
                    "validation_positive_rows",
                    "validation_years",
                ),
            ),
        ]
        selected_on = metrics.get("threshold_selected_on")
        if selected_on:
            metric_name = metrics.get("threshold_metric")
            suffix = f" by {_esc(metric_name)}" if metric_name else ""
            rows.append(
                ("Threshold selection", f"Selected on {_esc(selected_on)}{suffix}")
            )
        return rows

    fallback: list[tuple[str, str]] = []
    for key, label in (
        ("test_pr_auc", "Test PR-AUC"),
        ("val_pr_auc", "Validation PR-AUC"),
        ("validation_pr_auc", "Validation PR-AUC"),
        ("test_precision", "Test precision"),
        ("test_recall", "Test recall"),
        ("test_f1", "Test F1"),
    ):
        if key in metrics:
            fallback.append((label, _esc(metrics[key])))
    if not fallback:
        fallback = [
            ("Held-out metrics", "No held-out metrics are recorded in this dataset metadata.")
        ]
    return fallback
