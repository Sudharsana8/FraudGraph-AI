from __future__ import annotations

import html
import io
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard import (
    format_threshold,
    heldout_metric_rows,
    load_dataset_assets,
    preview_features,
    score_evidence,
)
from src.datasets.registry import load_registry
from src.explainability import (
    explanation_scale,
    explain_prediction,
    global_feature_importance,
    shap_sample_limit,
)
from src.features.schema import validate_features

st.set_page_config(
    page_title="FraudGraph-AI · Multi-dataset Forensics",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

:root {
  --fg-bg: #0e0f0f;
  --fg-raised: #141515;
  --fg-raised-2: #181919;
  --fg-ink: #e9e4da;
  --fg-ink-soft: #bdb7aa;
  --fg-muted: #918d83;
  --fg-faint: #6c6961;
  --fg-line: #2a2a27;
  --fg-line-strong: #3b3a34;
  --fg-orange: #d9772f;
  --fg-orange-soft: #e5a06a;
  --fg-red: #c4473b;
  --fg-mono: 'IBM Plex Mono', 'Cascadia Mono', Consolas, monospace;
  --fg-sans: 'IBM Plex Sans', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
  background-color: var(--fg-bg) !important;
  color: var(--fg-ink);
  font-family: var(--fg-sans);
}

.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp h5, .stApp h6, .stApp button, .stApp input, .stApp textarea,
.stApp [data-baseweb="select"] * {
  font-family: var(--fg-sans);
}

header[data-testid="stHeader"] {
  background: transparent;
  height: 0;
}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {
  display: none !important;
}
.block-container {
  max-width: 1460px;
  padding: 2.4rem 3rem 5rem 3rem;
}
@media (max-width: 900px) {
  .block-container { padding: 1.4rem 1.1rem 3rem 1.1rem; }
}
hr { border-color: var(--fg-line); }

/* Masthead */
.fg-topbar {
  display: flex; flex-wrap: wrap; justify-content: space-between; gap: .4rem 1rem;
  align-items: center; padding-bottom: .75rem; border-bottom: 1px solid var(--fg-line);
  font-family: var(--fg-mono); font-size: .68rem; letter-spacing: .16em;
  text-transform: uppercase; color: var(--fg-muted);
}
@media (max-width: 760px) {
  .fg-topbar { font-size: .58rem; letter-spacing: .1em; }
}
.fg-topbar .fg-mark { color: var(--fg-ink); font-weight: 500; }
.fg-topbar .fg-mark span { color: var(--fg-orange); }
.fg-hero {
  display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(260px, .75fr);
  gap: 2.6rem; align-items: end; padding: 2.6rem 0 2.2rem 0;
  border-bottom: 1px solid var(--fg-line); margin-bottom: 2.2rem;
}
@media (max-width: 900px) { .fg-hero { grid-template-columns: 1fr; gap: 1.8rem; } }
.fg-kicker {
  font-family: var(--fg-mono); font-size: .7rem; letter-spacing: .18em;
  text-transform: uppercase; color: var(--fg-orange); margin: 0 0 1.1rem 0;
}
.fg-title {
  font-size: clamp(2.7rem, 5.4vw, 4.9rem); line-height: .95;
  letter-spacing: -.035em; font-weight: 600; color: var(--fg-ink); margin: 0 0 1.1rem 0;
}
.fg-title em { font-style: normal; color: var(--fg-orange); }
.fg-lede {
  max-width: 62ch; color: var(--fg-ink-soft); font-size: 1rem; line-height: 1.62;
  margin: 0; font-weight: 400;
}
.fg-status { border-left: 2px solid var(--fg-orange); padding-left: 1.35rem; }
.fg-status-label {
  font-family: var(--fg-mono); font-size: .64rem; letter-spacing: .16em;
  text-transform: uppercase; color: var(--fg-faint); display: block;
}
.fg-status-value {
  font-family: var(--fg-mono); font-size: 1.32rem; letter-spacing: .05em;
  text-transform: uppercase; color: var(--fg-ink); margin: .3rem 0 1rem 0;
}
.fg-status-value.is-active { color: var(--fg-orange); }
.fg-meta { display: grid; gap: .42rem; }
.fg-meta-row {
  display: flex; justify-content: space-between; gap: 1rem; align-items: baseline;
  border-bottom: 1px dashed var(--fg-line); padding-bottom: .38rem;
}
.fg-meta-k {
  font-family: var(--fg-mono); font-size: .64rem; letter-spacing: .12em;
  text-transform: uppercase; color: var(--fg-faint); white-space: nowrap;
}
.fg-meta-v {
  font-family: var(--fg-mono); font-size: .72rem; color: var(--fg-ink-soft);
  text-align: right; word-break: break-word;
}
.fg-topbar, .fg-status, .fg-meta { font-family: var(--fg-mono); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 2.2rem; border-bottom: 1px solid var(--fg-line);
  padding: 0; margin-bottom: 2rem; background: transparent;
}
.stTabs [data-baseweb="tab"] {
  padding: .55rem 0 .75rem 0; background: transparent;
}
.stTabs [data-baseweb="tab"] p {
  font-family: var(--fg-mono) !important; font-size: .72rem !important;
  letter-spacing: .14em; text-transform: uppercase; color: var(--fg-muted) !important;
  white-space: nowrap;
}
.stTabs [aria-selected="true"] p { color: var(--fg-ink) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--fg-orange); height: 2px; }
.stTabs [data-baseweb="tab-border"] { background-color: transparent; }

/* Editorial sections */
.fg-section { margin: 0 0 1.15rem 0; }
.fg-section-index {
  display: block; font-family: var(--fg-mono); font-size: .66rem;
  letter-spacing: .16em; color: var(--fg-orange); text-transform: uppercase;
  margin-bottom: .35rem;
}
.fg-section-title {
  font-size: 1.34rem; font-weight: 500; letter-spacing: -.01em;
  color: var(--fg-ink); margin: 0; padding: 0;
}
.fg-section-copy {
  color: var(--fg-ink-soft); margin: .5rem 0 0 0; max-width: 72ch;
  line-height: 1.6; font-size: .92rem;
}
.fg-block-gap { height: 2.1rem; }
.fg-mini-title {
  font-family: var(--fg-mono); font-size: .68rem; letter-spacing: .16em;
  text-transform: uppercase; color: var(--fg-muted);
  margin: 0 0 .85rem 0; padding-bottom: .55rem; border-bottom: 1px solid var(--fg-line);
}

/* Dossier lists */
.fg-panel {
  background: var(--fg-raised); border: 1px solid var(--fg-line);
  padding: 1.3rem 1.45rem 1.35rem 1.45rem;
}
.fg-kv {
  display: grid; grid-template-columns: 10rem minmax(0, 1fr);
  gap: .48rem 1.1rem; margin: 0; font-size: .87rem;
}
.fg-kv dt {
  font-family: var(--fg-mono); font-size: .66rem; letter-spacing: .1em;
  text-transform: uppercase; color: var(--fg-faint); padding-top: .16rem;
}
.fg-kv dd { margin: 0; color: var(--fg-ink-soft); line-height: 1.5; }
.fg-kv dd strong { color: var(--fg-ink); font-weight: 500; }
.fg-kv .num, .fg-notice .num, .fg-source .num {
  font-family: var(--fg-mono); color: var(--fg-ink); font-variant-numeric: tabular-nums;
}
.fg-source {
  margin: .95rem 0 0 0; padding-top: .7rem; border-top: 1px dashed var(--fg-line);
  color: var(--fg-faint); font-size: .78rem; line-height: 1.55;
}

.fg-limits { list-style: none; margin: 0; padding: 0; counter-reset: limit; }
.fg-limits li {
  counter-increment: limit; position: relative;
  padding: .85rem 0 .9rem 2.7rem; border-bottom: 1px solid var(--fg-line);
  color: var(--fg-ink-soft); line-height: 1.58; font-size: .89rem;
}
.fg-limits li:first-child { border-top: 1px solid var(--fg-line); }
.fg-limits li::before {
  content: "0" counter(limit); position: absolute; left: 0; top: .98rem;
  font-family: var(--fg-mono); font-size: .66rem; letter-spacing: .08em;
  color: var(--fg-orange);
}
.fg-limits li strong {
  display: block; color: var(--fg-ink); font-weight: 500; margin-bottom: .12rem;
}

/* Side rail */
.fg-rail {
  background: var(--fg-raised); border: 1px solid var(--fg-line);
  border-top: 2px solid var(--fg-orange); padding: 1.35rem 1.45rem 1.5rem 1.45rem;
}
.fg-rail-title {
  font-family: var(--fg-mono); font-size: .66rem; letter-spacing: .16em;
  text-transform: uppercase; color: var(--fg-muted);
  margin: 1.45rem 0 .85rem 0; padding-bottom: .55rem;
  border-bottom: 1px solid var(--fg-line);
}
.fg-rail-title:first-child { margin-top: 0; }
.fg-steps { list-style: none; margin: 0; padding: 0; counter-reset: step; }
.fg-steps li {
  counter-increment: step; position: relative;
  padding: .4rem 0 .45rem 2.1rem; color: var(--fg-ink-soft);
  font-size: .84rem; line-height: 1.5; border-bottom: 1px dashed var(--fg-line);
}
.fg-steps li::before {
  content: "0" counter(step); position: absolute; left: 0; top: .47rem;
  font-family: var(--fg-mono); font-size: .62rem; letter-spacing: .06em;
  color: var(--fg-orange);
}
.fg-code {
  font-family: var(--fg-mono) !important; font-size: .69rem; line-height: 1.7;
  color: var(--fg-ink-soft); background: #0a0b0b;
  border: 1px solid var(--fg-line); padding: .75rem .85rem;
  overflow-x: auto; margin: .35rem 0 0 0; white-space: pre;
}
.fg-caution {
  margin-top: 1.35rem; border-left: 2px solid var(--fg-red);
  padding: .75rem .95rem; background: rgba(196, 71, 59, .08);
  color: var(--fg-ink-soft); font-size: .81rem; line-height: 1.58;
}
.fg-caution strong { color: var(--fg-ink); font-weight: 500; }

/* Status strip */
.fg-strip {
  display: flex; flex-wrap: wrap; border: 1px solid var(--fg-line);
  background: var(--fg-raised); margin-bottom: 1.35rem;
}
.fg-strip-item {
  flex: 1 1 128px; padding: .72rem 1rem .78rem 1rem;
  border-right: 1px solid var(--fg-line);
}
.fg-strip-item:last-child { border-right: none; }
.fg-strip-k {
  display: block; font-family: var(--fg-mono); font-size: .62rem;
  letter-spacing: .14em; text-transform: uppercase; color: var(--fg-faint);
  margin-bottom: .28rem;
}
.fg-strip-v {
  font-family: var(--fg-mono); font-size: .84rem; color: var(--fg-ink);
  word-break: break-word;
}
.fg-strip-v.is-flag { color: var(--fg-red); }
.fg-strip-v.is-cleared { color: var(--fg-ink-soft); }

/* Notices and empty state */
.fg-notice {
  border: 1px solid var(--fg-line); border-left: 2px solid var(--fg-orange);
  background: var(--fg-raised); padding: .85rem 1rem; margin-top: 1rem;
  color: var(--fg-ink-soft); font-size: .87rem; line-height: 1.58;
}
.fg-notice strong { color: var(--fg-ink); font-weight: 500; }
.fg-notice em { font-style: normal; color: var(--fg-orange-soft); }
.fg-empty {
  border: 1px dashed var(--fg-line-strong); padding: 2.4rem 2rem;
  background: var(--fg-raised); max-width: 780px;
}
.fg-empty-title {
  font-family: var(--fg-mono); font-size: .7rem; letter-spacing: .16em;
  text-transform: uppercase; color: var(--fg-orange); margin: 0 0 .65rem 0;
}
.fg-empty p { color: var(--fg-ink-soft); line-height: 1.62; margin: 0; max-width: 62ch; font-size: .9rem; }

/* Widgets */
[data-testid="stWidgetLabel"] p {
  font-family: var(--fg-mono) !important; font-size: .67rem !important;
  letter-spacing: .11em; text-transform: uppercase; color: var(--fg-muted) !important;
}
[data-testid="stFileUploaderDropzone"] {
  background: var(--fg-raised); border: 1px dashed var(--fg-line-strong);
  border-radius: 0; padding: 1.15rem 1rem;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--fg-orange); }
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--fg-ink-soft) !important; }
[data-testid="stFileUploaderDropzone"] button {
  background: transparent; border: 1px solid var(--fg-line-strong);
  color: var(--fg-ink); border-radius: 0;
}
[data-testid="stFileUploaderFile"] { color: var(--fg-ink-soft); }

.stButton button, .stDownloadButton button {
  border-radius: 0; font-family: var(--fg-mono) !important; font-size: .72rem;
  letter-spacing: .11em; text-transform: uppercase; font-weight: 500;
  min-height: 2.5rem;
}
.stButton button p, .stDownloadButton button p {
  font-family: var(--fg-mono) !important; font-size: .72rem !important;
  letter-spacing: .11em; text-transform: uppercase;
}
[data-testid="stBaseButton-primary"] {
  background: var(--fg-orange) !important; border: 1px solid var(--fg-orange) !important;
  color: #140d07 !important;
}
[data-testid="stBaseButton-primary"]:hover {
  background: #e58943 !important; border-color: #e58943 !important; color: #140d07 !important;
}
[data-testid="stBaseButton-primary"]:disabled {
  background: #2a2119 !important; border-color: #3a2d20 !important; color: #7b6a5b !important;
}
.stDownloadButton button {
  background: transparent !important; border: 1px solid var(--fg-line-strong) !important;
  color: var(--fg-ink) !important;
}
.stDownloadButton button:hover { border-color: var(--fg-orange) !important; color: var(--fg-orange-soft) !important; }

[data-baseweb="input"], [data-baseweb="base-input"] {
  background: var(--fg-raised) !important; border-radius: 0 !important;
}
[data-testid="stTextInput"] input {
  color: var(--fg-ink) !important; font-family: var(--fg-mono) !important; font-size: .82rem;
}
[data-baseweb="select"] > div {
  background: var(--fg-raised) !important; border-radius: 0 !important;
  border-color: var(--fg-line-strong) !important; color: var(--fg-ink) !important;
  font-family: var(--fg-mono); font-size: .8rem;
}
[data-testid="stCaptionContainer"], .stCaption {
  color: var(--fg-faint) !important; font-family: var(--fg-mono);
  font-size: .69rem; line-height: 1.6; letter-spacing: .01em;
}
[data-testid="stAlert"] {
  border-radius: 0; background: var(--fg-raised);
  border: 1px solid var(--fg-line); border-left: 2px solid var(--fg-orange);
}
[data-testid="stAlert"] p { color: var(--fg-ink-soft) !important; font-size: .86rem; }
[data-testid="stDataFrame"] { border: 1px solid var(--fg-line); }
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def esc(value) -> str:
    return html.escape(str(value))


def section(index: str, title: str, copy: str = "") -> str:
    copy_html = f'<p class="fg-section-copy">{esc(copy)}</p>' if copy else ""
    return (
        f'<div class="fg-section">'
        f'<span class="fg-section-index">{esc(index)}</span>'
        f'<h2 class="fg-section-title">{esc(title)}</h2>'
        f"{copy_html}"
        f"</div>"
    )


def kv_list(rows: list[tuple[str, str]]) -> str:
    cells = "".join(f"<dt>{esc(key)}</dt><dd>{value}</dd>" for key, value in rows)
    return f'<dl class="fg-kv">{cells}</dl>'


def status_strip(items: list[tuple[str, str, str]]) -> str:
    cells = "".join(
        f'<div class="fg-strip-item"><span class="fg-strip-k">{esc(label)}</span>'
        f'<span class="fg-strip-v {css_class}">{esc(value)}</span></div>'
        for label, value, css_class in items
    )
    return f'<div class="fg-strip">{cells}</div>'


def estimator_configuration(model) -> str:
    keys = (
        "n_estimators",
        "max_iter",
        "max_leaf_nodes",
        "min_samples_leaf",
        "class_weight",
        "random_state",
    )
    parts = [f"{key} = {getattr(model, key)}" for key in keys if hasattr(model, key)]
    return " · ".join(parts) if parts else "Saved estimator configuration"


def training_summary(metrics: dict) -> str:
    if "fit_rows" in metrics:
        return (
            f'<span class="num">{metrics["fit_rows"]:,}</span> labelled transactions · '
            f'time steps {esc(metrics.get("fit_steps", "—"))}'
        )
    if "train_rows" in metrics:
        positive = metrics.get("train_positive_rows")
        pos_text = (
            f' · <span class="num">{positive:,}</span> positive rows'
            if isinstance(positive, int) and not isinstance(positive, bool)
            else ""
        )
        return (
            f'<span class="num">{metrics["train_rows"]:,}</span> rows · '
            f'years {esc(metrics.get("train_years", "—"))}{pos_text}'
        )
    return "Training split details are not recorded in metadata"


def limitations_html(bundle, metrics: dict) -> str:
    if bundle.dataset_id == "elliptic":
        ev = metrics
        return (
            '<ol class="fg-limits">'
            "<li><strong>Temporal distribution shift.</strong> PR-AUC falls from "
            f'<span class="num">{ev["val_pr_auc"]:.4f}</span> on the validation window '
            f'(time steps {esc(ev["val_steps"])}) to <span class="num">{ev["test_pr_auc"]:.4f}</span> '
            f'on the later test window (time steps {esc(ev["test_steps"])}).</li>'
            "<li><strong>Low illicit recall at the default threshold.</strong> At 0.90 the model "
            f'flags {ev["tp"]} of {ev["tp"] + ev["fn"]} illicit test transactions (recall '
            f'{ev["illicit_recall"]:.2f}) and misses {ev["fn"]}. Precision is '
            f'{ev["illicit_precision"]:.2f}; coverage is limited.</li>'
            "<li><strong>Accuracy is misleading on its own.</strong> The "
            f'{ev["test_accuracy_pct"]:.1f}% accuracy is dominated by the class imbalance '
            f'({ev["fp"] + ev["tn"]:,} licit vs {ev["tp"] + ev["fn"]} illicit). Compare thresholds '
            "using PR-AUC and per-class recall.</li>"
            "<li><strong>Dataset scope.</strong> Trained only on labelled Elliptic Bitcoin "
            f'transactions from time steps {esc(ev["fit_steps"])}; rows labelled unknown were '
            "excluded. Records far outside that feature distribution are unreliable.</li>"
            "<li><strong>Feature scope.</strong> The saved model uses time_step plus 165 "
            "anonymised numeric features. Graph degree columns (in_degree, out_degree, "
            "total_degree) are not part of this artifact and are rejected on upload.</li>"
            "<li><strong>Decision support, not proof.</strong> Scores are statistical risk "
            "estimates for human review. Changing the threshold trades precision against recall, "
            "and no live blockchain data is monitored.</li>"
            "</ol>"
        )
    items = "".join(f"<li>{esc(item)}</li>" for item in bundle.limitations)
    if not items:
        items = "<li>No limitations were recorded in the dataset metadata.</li>"
    return f'<ol class="fg-limits">{items}</ol>'


def test_reference_phrase(bundle, metrics: dict) -> str:
    threshold_text = format_threshold(bundle.default_threshold)
    tp = fp = positive_total = None
    if "tp" in metrics:
        tp = metrics.get("tp")
        fp = metrics.get("fp")
        positive_total = metrics.get("test_illicit")
        if (
            not isinstance(positive_total, int)
            and isinstance(tp, int)
            and isinstance(metrics.get("fn"), int)
        ):
            positive_total = tp + metrics["fn"]
    elif isinstance(metrics.get("test_confusion_matrix"), dict):
        matrix = metrics["test_confusion_matrix"]
        tp = matrix.get("tp")
        fp = matrix.get("fp")
        positive_total = metrics.get("test_positive_rows")

    if not all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in (tp, fp, positive_total)
    ):
        return ""

    pos_label = bundle.class_labels[bundle.positive_class].lower()
    fp_word = "positive" if fp == 1 else "positives"
    return (
        f'Offline test reference at {threshold_text}: <span class="num">{tp:,}</span> of '
        f'<span class="num">{positive_total:,}</span> {esc(pos_label)} rows flagged '
        f'(<span class="num">{fp:,}</span> false {fp_word}).'
    )


# ---------------------------------------------------------------------------
# Registry, dataset selection and bundle loading
# ---------------------------------------------------------------------------
try:
    registry = load_registry()
except Exception as exc:
    st.markdown(
        section("System fault", "Dataset registry unavailable")
        + f'<div class="fg-caution"><strong>{esc(type(exc).__name__)}</strong><br>'
        f"{esc(exc)}</div>",
        unsafe_allow_html=True,
    )
    st.stop()

dataset_ids = registry.list_datasets()
if not dataset_ids:
    st.markdown(
        section("System fault", "No enabled datasets")
        + '<div class="fg-caution">The dataset registry has no enabled datasets.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

if st.session_state.get("fg_dataset") not in dataset_ids:
    st.session_state.pop("fg_dataset", None)

default_dataset = (
    registry.default_dataset
    if registry.default_dataset in dataset_ids
    else dataset_ids[0]
)
display_names = {
    dataset_id: registry.get_entry(dataset_id).display_name
    for dataset_id in dataset_ids
}

selector_col, guidance_col = st.columns([1, 2.2], gap="large")
with selector_col:
    selected_id = st.selectbox(
        "Dataset",
        options=list(dataset_ids),
        index=list(dataset_ids).index(default_dataset),
        format_func=lambda dataset_id: display_names.get(dataset_id, dataset_id),
        key="fg_dataset",
        help=(
            "Choose one dataset. Each bundle has its own features, threshold, labels and "
            "score column."
        ),
    )

entry = registry.get_entry(selected_id)
with guidance_col:
    st.caption(
        f"{entry.description} Metrics and results are shown for the selected dataset only "
        "and are never combined across datasets."
    )


@st.cache_resource(show_spinner=False)
def get_dataset_assets(dataset_id: str):
    return load_dataset_assets(load_registry(), dataset_id)


try:
    bundle, model, feature_names = get_dataset_assets(selected_id)
except Exception as exc:  # never fall back to fabricated scores
    st.markdown(
        '<div class="fg-topbar">'
        '<span class="fg-mark">FRAUDGRAPH<span>/</span>AI &nbsp;//&nbsp; DIGITAL FORENSICS UNIT</span>'
        f"<span>DATASET · {esc(entry.display_name)} · READ-ONLY</span>"
        "</div>"
        + section("System fault", f"Model bundle unavailable for {entry.display_name}")
        + f'<div class="fg-caution"><strong>{esc(type(exc).__name__)}</strong><br>{esc(exc)}<br><br>'
        f"Expected artifact: {esc(entry.model_path)}</div>",
        unsafe_allow_html=True,
    )
    st.stop()

results_by_dataset = st.session_state.setdefault("fg_results_by_dataset", {})
results_state = results_by_dataset.get(selected_id)

artifact_relative = bundle.model_path.relative_to(PROJECT_ROOT).as_posix()
metrics = dict(bundle.metrics)
feature_count = len(feature_names)
feature_preview = preview_features(feature_names)
threshold_text = format_threshold(bundle.default_threshold)
positive_class = bundle.positive_class
negative_class = bundle.negative_class
positive_label = bundle.class_labels[positive_class]
negative_label = bundle.class_labels[negative_class]
positive_lower = positive_label.lower()
negative_lower = negative_label.lower()
score_column = bundle.score_column
id_column = bundle.id_column
optional_columns = list(bundle.optional_columns)

default_threshold = float(bundle.default_threshold)
is_two_decimal = abs(default_threshold * 100 - round(default_threshold * 100)) < 1e-9
threshold_step = 0.01 if is_two_decimal else 0.001
threshold_format = "%.2f" if is_two_decimal else "%.4f"

# ---------------------------------------------------------------------------
# Masthead
# ---------------------------------------------------------------------------
if results_state is not None:
    status_text = "file scored"
    status_class = "fg-status-value is-active"
    last_file = results_state["filename"]
else:
    status_text = "standby · ready"
    status_class = "fg-status-value"
    last_file = "—"

model_descriptor = type(model).__name__
if hasattr(model, "n_estimators"):
    model_descriptor += f" · {getattr(model, 'n_estimators')} trees"

masthead_meta = [
    ("Dataset", bundle.display_name),
    ("Model", model_descriptor),
    ("Schema", f"{feature_count} numeric features"),
    ("Threshold", f"{threshold_text} default"),
    ("Last file", last_file),
]
masthead_meta_html = "".join(
    f'<div class="fg-meta-row"><span class="fg-meta-k">{esc(k)}</span>'
    f'<span class="fg-meta-v">{esc(v)}</span></div>'
    for k, v in masthead_meta
)

hero_lede = (
    f"A local review surface for {bundle.display_name}. Upload a {feature_count}-feature CSV "
    f"and the saved {type(model).__name__} scores each row for {positive_lower} risk. "
    "Offline evaluation only — no live monitoring, no case data fabricated."
)

st.markdown(
    '<div class="fg-topbar">'
    '<span class="fg-mark">FRAUDGRAPH<span>/</span>AI &nbsp;//&nbsp; DIGITAL FORENSICS UNIT</span>'
    f"<span>ARTIFACT · {esc(bundle.model_path.name)} · READ-ONLY</span>"
    "</div>"
    '<div class="fg-hero">'
    "<div>"
    f'<p class="fg-kicker">Investigation workstation · {esc(bundle.display_name)}</p>'
    '<h1 class="fg-title">Transaction <em>forensics</em>,<br>read like evidence.</h1>'
    f'<p class="fg-lede">{esc(hero_lede)}</p>'
    "</div>"
    '<div class="fg-status">'
    '<span class="fg-status-label">Investigation status</span>'
    f'<div class="{status_class}">{esc(status_text)}</div>'
    f'<div class="fg-meta">{masthead_meta_html}</div>'
    "</div>"
    "</div>",
    unsafe_allow_html=True,
)

overview_tab, analysis_tab, results_tab, explain_tab = st.tabs(
    [
        "01 · Overview",
        "02 · Analysis",
        "03 · Results",
        "04 · Explainability",
    ]
)

# ---------------------------------------------------------------------------
# 01 — Dataset overview
# ---------------------------------------------------------------------------
with overview_tab:
    main_col, rail_col = st.columns([1.6, 1], gap="large")

    with main_col:
        st.markdown(
            section(
                "01.A / Dataset and model dossier",
                "The selected bundle under examination",
                "Every score in this workstation comes from one frozen scikit-learn estimator "
                "loaded through the dataset registry. Metrics, thresholds and labels on this "
                "page belong to the selected dataset only.",
            ),
            unsafe_allow_html=True,
        )
        model_rows = [
            (
                "Dataset",
                f"<strong>{esc(bundle.display_name)}</strong> · {esc(entry.description)}",
            ),
            (
                "Target",
                f"<strong>{esc(bundle.target_name)}</strong> · {esc(bundle.target_description)}",
            ),
            (
                "Labels",
                f"<strong>{esc(positive_class)} = {esc(positive_label)}</strong> · "
                f"<strong>{esc(negative_class)} = {esc(negative_label)}</strong> · "
                f'score column <span class="num">{esc(score_column)}</span>',
            ),
            ("Estimator", f"<strong>{esc(type(model).__name__)}</strong>"),
            ("Artifact", f'<span class="num">{esc(artifact_relative)}</span>'),
            ("Configuration", esc(estimator_configuration(model))),
            ("Fitted records", training_summary(metrics)),
            (
                "Input schema",
                f'<span class="num">{feature_count}</span> numeric features · '
                f"{esc(feature_preview)}",
            ),
            (
                "Preprocessing",
                "None stored in the artifact — inputs are validated and scored as supplied"
                if bundle.preprocessor_path is None
                else f'<span class="num">{esc(bundle.preprocessor_path)}</span>',
            ),
            (
                "Decision rule",
                f"{esc(positive_label)} when P({esc(score_column)}) ≥ threshold · default "
                f'<span class="num">{esc(threshold_text)}</span>',
            ),
        ]
        if bundle.label_notes:
            model_rows.append(("Label notes", esc(bundle.label_notes)))
        st.markdown(f'<div class="fg-panel">{kv_list(model_rows)}</div>', unsafe_allow_html=True)

        st.markdown('<div class="fg-block-gap"></div>', unsafe_allow_html=True)

        st.markdown(
            section(
                "01.B / Held-out evaluation",
                "Actual test-set metrics for this dataset",
                "Measured once on this dataset's temporal split. Metrics from different "
                "datasets are not combined or compared here.",
            ),
            unsafe_allow_html=True,
        )
        metric_rows = heldout_metric_rows(bundle)
        metadata_relative = (
            bundle.metadata_path.relative_to(PROJECT_ROOT).as_posix()
            if bundle.metadata_path is not None
            else "dataset metadata"
        )
        st.markdown(
            '<div class="fg-panel">'
            + kv_list(metric_rows)
            + '<p class="fg-source">Source: saved dataset metadata ('
            f'<span class="num">{esc(metadata_relative)}</span>) for the saved artifact. '
            "These are historical offline test-set results for this dataset only, not live or "
            "production performance.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="fg-block-gap"></div>', unsafe_allow_html=True)

        st.markdown(
            section(
                "01.C / Model limitations",
                "What this model cannot tell you",
            ),
            unsafe_allow_html=True,
        )
        st.markdown(limitations_html(bundle, metrics), unsafe_allow_html=True)

    with rail_col:
        if results_state is not None:
            case_html = (
                f"<strong>{esc(results_state['filename'])}</strong><br>"
                f"Threshold {format_threshold(results_state['threshold'])} · "
                f"{results_state['positive']:,} {esc(results_state['positive_label'])} · "
                f"{results_state['negative']:,} {esc(results_state['negative_label'])}<br>"
                f"Scored {esc(results_state['scored_at'])}"
            )
        else:
            case_html = "No evidence file scored for this dataset in this session"

        workflow_features = (
            f"{feature_count} numeric features"
            if feature_count <= 8
            else f"{feature_count} numeric features ({esc(feature_preview)})"
        )
        st.markdown(
            '<div class="fg-rail">'
            '<p class="fg-rail-title">Session</p>'
            + kv_list(
                [
                    (
                        "Model state",
                        f"{esc(type(model).__name__)} loaded · cached for the session",
                    ),
                    ("Case file", case_html),
                    ("Default threshold", f'<span class="num">{esc(threshold_text)}</span>'),
                    ("Score column", f'<span class="num">{esc(score_column)}</span>'),
                ]
            )
            + '<p class="fg-rail-title">Workflow</p>'
            '<ol class="fg-steps">'
            f"<li>Select a dataset and confirm its {workflow_features}.</li>"
            f"<li>Upload a CSV that matches the dataset schema.</li>"
            f"<li>Set a decision threshold — default {esc(threshold_text)}.</li>"
            "<li>Run analysis through the registry-backed bundle predictor.</li>"
            "<li>Review, search, filter, sort and export the predictions.</li>"
            "</ol>"
            '<div class="fg-caution"><strong>Evaluation is offline.</strong> All metrics describe '
            f"historical test-set performance on {esc(bundle.display_name)}. This workstation "
            "does not monitor live sources, and a high score is not proof of "
            f"{esc(positive_lower)}.</div>"
            "</div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# 02 — Dataset analysis
# ---------------------------------------------------------------------------
with analysis_tab:
    st.markdown(
        section(
            "02 / Dataset analysis",
            "Submit a feature file for scoring",
            f"Upload a CSV that matches the {bundle.display_name} model schema "
            f"({feature_count} numeric features). Validation and inference run locally through "
            "the selected dataset bundle and generic predictor.",
        ),
        unsafe_allow_html=True,
    )

    input_col, spec_col = st.columns([1.35, 1], gap="large")

    with input_col:
        required_help = (
            f"Header row must contain the {feature_count} model feature columns "
            f"({feature_preview})."
        )
        if optional_columns:
            required_help += (
                " Optional reference columns are ignored by the model: "
                + ", ".join(optional_columns)
                + "."
            )
        uploaded_file = st.file_uploader(
            "Evidence file · CSV",
            type=["csv"],
            accept_multiple_files=False,
            key=f"fg_upload_{selected_id}",
            help=required_help,
        )

        threshold = st.slider(
            f"Decision threshold · P({positive_label})",
            min_value=0.0,
            max_value=1.0,
            value=default_threshold,
            step=threshold_step,
            format=threshold_format,
            key=f"fg_threshold_{selected_id}",
            help=(
                f"Rows with {score_column} >= threshold are labelled {positive_label} "
                f"({positive_class}); all others are labelled {negative_label} "
                f"({negative_class})."
            ),
        )

        if bundle.dataset_id == "elliptic":
            threshold_caption = (
                f"Default {threshold_text} was selected on the validation split. On the offline "
                "test split it gives high precision but low recall — see model limitations."
            )
        else:
            selected_on = metrics.get("threshold_selected_on", "validation")
            threshold_caption = (
                f"Default {threshold_text} was selected on {selected_on} data. On the offline "
                "test split, temporal drift lowers precision and recall — see model limitations."
            )
        st.caption(threshold_caption)

        run_clicked = st.button(
            "Run analysis",
            type="primary",
            disabled=uploaded_file is None,
            width="stretch",
            key=f"fg_run_{selected_id}",
        )

        notice_html = st.session_state.pop(f"fg_notice_{selected_id}", None)
        if notice_html:
            st.markdown(notice_html, unsafe_allow_html=True)

        if run_clicked and uploaded_file is not None:
            try:
                payload = uploaded_file.getvalue()
                if not payload:
                    raise ValueError("The uploaded file is empty.")
                evidence = pd.read_csv(io.BytesIO(payload))
            except pd.errors.EmptyDataError:
                st.error("The uploaded file contains no parsable data.")
            except pd.errors.ParserError as exc:
                st.error(f"The uploaded file could not be parsed as CSV: {exc}")
            except UnicodeDecodeError:
                st.error(
                    "The uploaded file is not valid UTF-8 text. Export the CSV as UTF-8 and retry."
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                try:
                    display, positive_count, negative_count = score_evidence(
                        evidence,
                        bundle,
                        model=model,
                        threshold=float(threshold),
                    )
                except (ValueError, TypeError) as exc:
                    st.error(
                        f"Dataset rejected by schema validation for {bundle.display_name} — {exc}"
                    )
                else:
                    try:
                        explanation_features = validate_features(
                            evidence,
                            feature_names,
                            optional_columns=optional_columns,
                        )
                    except Exception:
                        explanation_features = None
                    results_by_dataset[selected_id] = {
                        "frame": display,
                        "threshold": float(threshold),
                        "filename": Path(uploaded_file.name).name,
                        "scored_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "rows": int(len(display)),
                        "positive": positive_count,
                        "negative": negative_count,
                        "positive_label": positive_label,
                        "negative_label": negative_label,
                        "score_column": score_column,
                        "features": explanation_features,
                    }
                    st.session_state["fg_results_by_dataset"] = results_by_dataset
                    st.session_state.pop(f"fg_shap_row_{selected_id}", None)
                    st.session_state.pop(f"fg_shap_global_{selected_id}", None)
                    st.session_state[f"fg_notice_{selected_id}"] = (
                        '<div class="fg-notice"><strong>Analysis complete.</strong> '
                        f'<span class="num">{len(display):,}</span> rows scored at threshold '
                        f'<span class="num">{format_threshold(float(threshold))}</span> — '
                        f'<span class="num">{positive_count:,}</span> {esc(positive_label)} · '
                        f'<span class="num">{negative_count:,}</span> {esc(negative_label)}. '
                        "Open the <em>Results</em> tab to search, filter and export.</div>"
                    )
                    st.rerun()

    with spec_col:
        if feature_count <= 8:
            required_features_html = esc(", ".join(feature_names))
            feature_csv = ",".join(feature_names)
        else:
            required_features_html = (
                f"{esc(feature_names[0])}, {esc(feature_names[1])} … "
                f"{esc(feature_names[-1])}"
            )
            feature_csv = (
                f"{feature_names[0]},{feature_names[1]},{feature_names[2]},"
                f"...,{feature_names[-1]}"
            )

        optional_html = (
            ", ".join(esc(column) for column in optional_columns)
            if optional_columns
            else "None"
        )
        if optional_columns:
            optional_html += (
                " — shown for reference in results, never passed to the model"
            )

        rejected_html = "Missing, duplicate or unknown columns"
        if bundle.dataset_id == "elliptic":
            rejected_html += " (including graph degree columns for Elliptic)"
        rejected_html += (
            ", non-numeric or boolean values, NaN, ±Inf, empty files"
        )

        accepted_shapes = f"# model-ready features\n{feature_csv}"
        if optional_columns:
            accepted_shapes += (
                "\n\n# optional reference columns (ignored by the model)\n"
                + ",".join(optional_columns)
            )

        threshold_behavior = (
            f"The {esc(score_column)} is the model probability estimate for positive class "
            f"<strong>{esc(positive_label)}</strong> ({esc(positive_class)}). Rows at or above "
            f"the threshold are labelled {esc(positive_label)}; the rest are "
            f"{esc(negative_label)}. "
        )
        reference = test_reference_phrase(bundle, metrics)
        if reference:
            threshold_behavior += reference + " "
        threshold_behavior += (
            "Lowering the threshold surfaces more positives at the cost of precision."
        )

        st.markdown(
            '<div class="fg-rail">'
            '<p class="fg-rail-title">Input contract</p>'
            + kv_list(
                [
                    (
                        "Required",
                        f"CSV with a header row containing "
                        f'<span class="num">{feature_count}</span> numeric columns: '
                        f"{required_features_html}",
                    ),
                    ("Optional", optional_html),
                    ("Rejected", rejected_html),
                ]
            )
            + '<p class="fg-rail-title">Accepted shapes</p>'
            f'<pre class="fg-code">{esc(accepted_shapes)}</pre>'
            '<p class="fg-rail-title">Threshold behaviour</p>'
            '<p style="color:var(--fg-ink-soft);font-size:.84rem;line-height:1.58;margin:0;">'
            f"{threshold_behavior}</p>"
            "</div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# 03 — Investigation results
# ---------------------------------------------------------------------------
with results_tab:
    st.markdown(
        section(
            "03 / Investigation results",
            "Review, filter and export scored records",
            f"Results for {bundle.display_name} live in this browser session only. Search across "
            f"identifiers and labels, isolate {positive_lower} rows, sort by {score_column} and "
            "export the current view.",
        ),
        unsafe_allow_html=True,
    )

    results_state = results_by_dataset.get(selected_id)

    if results_state is None:
        st.markdown(
            '<div class="fg-empty">'
            '<p class="fg-empty-title">No evidence file scored for this dataset</p>'
            f"<p>Nothing has been analysed for <strong>{esc(bundle.display_name)}</strong> in "
            "this session yet. Open the <strong>02 · Analysis</strong> tab, upload a CSV with "
            f"the {feature_count} model features and run the analysis. "
            "Predictions and exports will appear here — no placeholder or simulated results are "
            "generated.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        score_frame = results_state["frame"]
        result_score_column = results_state["score_column"]

        if bundle.dataset_id == "elliptic":
            flag_label = "Flagged illicit"
            clear_label = "Cleared licit"
        else:
            flag_label = f"Flagged · {results_state['positive_label']}"
            clear_label = f"Not flagged · {results_state['negative_label']}"

        st.markdown(
            status_strip(
                [
                    ("Source", results_state["filename"], ""),
                    ("Records", f"{results_state['rows']:,}", ""),
                    (
                        "Threshold",
                        format_threshold(results_state["threshold"]),
                        "",
                    ),
                    (flag_label, f"{results_state['positive']:,}", "is-flag"),
                    (clear_label, f"{results_state['negative']:,}", "is-cleared"),
                    ("Scored at", results_state["scored_at"], ""),
                ]
            ),
            unsafe_allow_html=True,
        )

        id_placeholder = id_column or "identifier"
        search_query = st.text_input(
            "Search results",
            placeholder=f"{id_placeholder}, label, source metadata or row…",
            key=f"fg_search_{selected_id}",
        )
        filter_col, sort_col = st.columns(2, gap="medium")
        with filter_col:
            prediction_filter = st.selectbox(
                "Prediction filter",
                [
                    "All predictions",
                    f"{results_state['positive_label']} only",
                    f"{results_state['negative_label']} only",
                ],
                key=f"fg_filter_{selected_id}",
            )
        with sort_col:
            sort_order = st.selectbox(
                f"Sort · {result_score_column}",
                ["Highest first", "Lowest first", "Original order"],
                key=f"fg_sort_{selected_id}",
            )

        view = score_frame
        if prediction_filter == f"{results_state['positive_label']} only":
            view = view[view["Prediction"] == positive_class]
        elif prediction_filter == f"{results_state['negative_label']} only":
            view = view[view["Prediction"] == negative_class]

        query = (search_query or "").strip().lower()
        if query:
            searchable_columns = ["Label", "Prediction", "Row"]
            if id_column and id_column in view.columns:
                searchable_columns.append(id_column)
            searchable_columns.extend(
                column for column in view.columns if column.startswith("Source ")
            )
            mask = pd.Series(False, index=view.index)
            for column in searchable_columns:
                mask = mask | view[column].astype(str).str.lower().str.contains(
                    query, regex=False
                )
            view = view[mask]

        if sort_order == "Highest first":
            view = view.sort_values(result_score_column, ascending=False, kind="mergesort")
        elif sort_order == "Lowest first":
            view = view.sort_values(result_score_column, ascending=True, kind="mergesort")

        st.caption(
            f"Showing {len(view):,} of {results_state['rows']:,} scored records · "
            f"threshold {format_threshold(results_state['threshold'])} · "
            f"{positive_class} = {positive_label}, {negative_class} = {negative_label}"
        )

        if view.empty:
            st.warning("No records match the current search or filter.")
        else:
            column_config = {
                "Row": st.column_config.NumberColumn(
                    "Row",
                    format="%d",
                    help="Original row index in the uploaded CSV.",
                ),
                "Prediction": st.column_config.NumberColumn(
                    "Prediction",
                    format="%d",
                    help=f"{positive_class} = {positive_label}, {negative_class} = {negative_label}",
                ),
                "Label": st.column_config.TextColumn("Label"),
                result_score_column: st.column_config.NumberColumn(
                    result_score_column.replace("_", " ").capitalize(),
                    format="%.4f",
                ),
            }
            if id_column and id_column in view.columns:
                column_config[id_column] = st.column_config.TextColumn(id_column)
            for column in view.columns:
                if column.startswith("Source "):
                    column_config[column] = st.column_config.TextColumn(
                        column,
                        help="Reference value from the uploaded file. Never passed to the model.",
                    )

            table_height = min(620, max(110, 42 + 35 * len(view)))
            st.dataframe(
                view,
                hide_index=True,
                width="stretch",
                height=table_height,
                column_config=column_config,
            )

        csv_bytes = view.to_csv(index=False).encode("utf-8")
        safe_stem = re.sub(
            r"[^A-Za-z0-9_-]+", "_", Path(results_state["filename"]).stem
        ).strip("_")
        download_name = (
            f"{safe_stem or 'fraudgraph'}_{selected_id}_predictions_"
            f"t{results_state['threshold']:.2f}.csv"
        )

        st.download_button(
            "Download results CSV",
            data=csv_bytes,
            file_name=download_name,
            mime="text/csv",
            disabled=view.empty,
            key=f"fg_download_{selected_id}",
        )
        row_word = "row" if len(view) == 1 else "rows"
        st.caption(
            f"Exports the current filtered and sorted view ({len(view):,} {row_word}) as "
            f"{download_name}. Probabilities are model estimates for human review."
        )

# ---------------------------------------------------------------------------
# 04 — Explainability (optional SHAP)
# ---------------------------------------------------------------------------
with explain_tab:
    st.markdown(
        section(
            "04 / Explainability",
            "Understand individual predictions and overall feature importance",
            "SHAP shows how much each input feature pushed a prediction toward or "
            "away from the positive class for the selected dataset. SHAP is optional: "
            "if it is unavailable or fails, predictions and Results stay unchanged.",
        ),
        unsafe_allow_html=True,
    )

    scale = explanation_scale(bundle.dataset_id)
    st.markdown(
        '<div class="fg-notice">'
        f'<strong>SHAP scale for {esc(bundle.display_name)}: '
        f'{esc(scale["label"])}.</strong> {esc(scale["description"])}'
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"{scale['equation']} SHAP values are never combined across datasets."
    )

    explain_state = results_by_dataset.get(selected_id)
    if explain_state is None:
        st.markdown(
            '<div class="fg-empty">'
            '<p class="fg-empty-title">No scored evidence to explain</p>'
            f"<p>Nothing has been analysed for <strong>{esc(bundle.display_name)}</strong> "
            "in this session yet. Open the <strong>02 · Analysis</strong> tab, score a "
            "CSV, then return here to explain individual rows and overall feature "
            "importance.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    elif explain_state.get("features") is None:
        st.warning(
            "The scored feature rows are not available for this session. Run the "
            "analysis again to enable explanations. Predictions and Results are unchanged."
        )
    else:
        explanation_features = explain_state["features"]
        explanation_frame = explain_state["frame"]
        explanation_signature = (
            f"{explain_state['filename']}|{explain_state['scored_at']}"
        )
        row_key = f"fg_shap_row_{selected_id}"
        global_key = f"fg_shap_global_{selected_id}"

        st.markdown('<div class="fg-block-gap"></div>', unsafe_allow_html=True)
        st.markdown(
            section(
                "04.A / Individual prediction",
                "Why did the model score this row?",
                "Choose a scored row. The table shows the base value and the "
                "contribution of each feature in the selected dataset's SHAP scale.",
            ),
            unsafe_allow_html=True,
        )

        score_label = explain_state["score_column"]
        scores = explanation_frame[score_label].to_numpy(dtype=float)
        ordered_positions = np.argsort(-scores, kind="stable").tolist()

        def row_option_label(position: int) -> str:
            parts = [f"Row {position}"]
            if id_column and id_column in explanation_frame.columns:
                parts.append(str(explanation_frame.iloc[position][id_column]))
            parts.append(f"{score_label}={float(scores[position]):.4f}")
            parts.append(str(explanation_frame.iloc[position]["Label"]))
            return " · ".join(parts)

        selected_position = st.selectbox(
            "Prediction to explain",
            options=ordered_positions,
            format_func=row_option_label,
            key=f"fg_shap_row_select_{selected_id}",
        )

        row_request_signature = f"{explanation_signature}|{selected_position}"
        explain_row_clicked = st.button(
            "Explain this prediction",
            type="primary",
            key=f"fg_shap_row_button_{selected_id}",
        )
        stored_row = st.session_state.get(row_key)
        if explain_row_clicked:
            with st.spinner("Computing SHAP values for this prediction..."):
                try:
                    row_explanation = explain_prediction(
                        model,
                        bundle,
                        explanation_features,
                        selected_position,
                    )
                except Exception as exc:
                    stored_row = {
                        "signature": row_request_signature,
                        "error": str(exc),
                        "result": None,
                    }
                else:
                    stored_row = {
                        "signature": row_request_signature,
                        "error": None,
                        "result": row_explanation,
                    }
            st.session_state[row_key] = stored_row

        if stored_row and stored_row.get("signature") == row_request_signature:
            if stored_row.get("error"):
                st.warning(
                    "SHAP explanation unavailable for this prediction: "
                    f"{stored_row['error']} Predictions and Results are unchanged."
                )
            else:
                row_explanation = stored_row["result"]
                probability_text = (
                    f"{row_explanation.predicted_probability:.4f}"
                    if row_explanation.predicted_probability is not None
                    else "—"
                )
                st.markdown(
                    status_strip(
                        [
                            ("Row", f"{row_explanation.row_position}", ""),
                            ("Predicted probability", probability_text, ""),
                            ("Base value", f"{row_explanation.base_value:.4f}", ""),
                            (
                                scale["raw_score_label"],
                                f"{row_explanation.raw_score:.4f}",
                                "",
                            ),
                            ("SHAP scale", scale["label"], ""),
                        ]
                    ),
                    unsafe_allow_html=True,
                )
                contribution_table = row_explanation.contributions
                table_height = min(
                    460, max(140, 42 + 35 * len(contribution_table))
                )
                st.dataframe(
                    contribution_table,
                    hide_index=True,
                    width="stretch",
                    height=table_height,
                    column_config={
                        "Feature": st.column_config.TextColumn("Feature"),
                        "Value": st.column_config.NumberColumn(
                            "Feature value", format="%.4g"
                        ),
                        "SHAP value": st.column_config.NumberColumn(
                            f"SHAP value ({scale['unit']})", format="%.4f"
                        ),
                        "Direction": st.column_config.TextColumn("Direction"),
                    },
                )
                st.caption(
                    "Rows are sorted by absolute SHAP value. Direction shows the "
                    f"effect on class {positive_class} ({positive_label}). "
                    f"{scale['equation']}"
                )

        st.markdown('<div class="fg-block-gap"></div>', unsafe_allow_html=True)
        sample_limit = shap_sample_limit(selected_id)
        st.markdown(
            section(
                "04.B / Overall feature importance",
                "Which features matter most across scored rows?",
                "Overall importance is the mean absolute SHAP value across a bounded, "
                "evenly spaced sample of scored rows from the current file. It uses "
                "only this dataset and is never compared with another dataset.",
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            f"Sample limit for {bundle.display_name}: {sample_limit} rows. "
            f"Current file: {len(explanation_frame):,} scored rows."
        )
        explain_global_clicked = st.button(
            "Compute overall feature importance",
            key=f"fg_shap_global_button_{selected_id}",
        )
        stored_global = st.session_state.get(global_key)
        if explain_global_clicked:
            with st.spinner(
                "Computing SHAP feature importance for a bounded sample..."
            ):
                try:
                    global_explanation = global_feature_importance(
                        model,
                        bundle,
                        explanation_features,
                    )
                except Exception as exc:
                    stored_global = {
                        "signature": explanation_signature,
                        "error": str(exc),
                        "result": None,
                    }
                else:
                    stored_global = {
                        "signature": explanation_signature,
                        "error": None,
                        "result": global_explanation,
                    }
            st.session_state[global_key] = stored_global

        if stored_global and stored_global.get("signature") == explanation_signature:
            if stored_global.get("error"):
                st.warning(
                    "SHAP overall feature importance is unavailable: "
                    f"{stored_global['error']} Predictions and Results are unchanged."
                )
            else:
                global_explanation = stored_global["result"]
                st.markdown(
                    status_strip(
                        [
                            (
                                "Rows explained",
                                f"{global_explanation.sampled_rows:,} of "
                                f"{global_explanation.total_rows:,}",
                                "",
                            ),
                            ("Sample limit", f"{global_explanation.sample_limit:,}", ""),
                            ("Features", f"{len(global_explanation.importance):,}", ""),
                            ("SHAP scale", scale["label"], ""),
                        ]
                    ),
                    unsafe_allow_html=True,
                )
                importance_table = global_explanation.importance.head(20)
                importance_height = min(
                    460, max(140, 42 + 35 * len(importance_table))
                )
                st.dataframe(
                    importance_table,
                    hide_index=True,
                    width="stretch",
                    height=importance_height,
                    column_config={
                        "Feature": st.column_config.TextColumn("Feature"),
                        "Mean absolute SHAP": st.column_config.NumberColumn(
                            f"Mean absolute SHAP ({scale['unit']})",
                            format="%.4f",
                        ),
                    },
                )
                shown = len(importance_table)
                total_features = len(global_explanation.importance)
                if shown < total_features:
                    st.caption(
                        f"Showing the top {shown} of {total_features} features, sorted "
                        f"by mean absolute SHAP value. Values use the {scale['label']} "
                        f"for {bundle.display_name}."
                    )
                else:
                    st.caption(
                        f"Showing all {total_features} features, sorted by mean "
                        f"absolute SHAP value. Values use the {scale['label']} for "
                        f"{bundle.display_name}."
                    )
