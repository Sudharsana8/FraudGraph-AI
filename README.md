# FraudGraph-AI

FraudGraph-AI is a Python and Streamlit project for exploring machine-learning models that flag potentially fraudulent Bitcoin activity. It ships a small, reusable inference backend, a versioned dataset/model registry, a bundled BitcoinHeist baseline model for the public default workflow, a documented Elliptic baseline that can be enabled locally, SHAP-based explainability, and an interactive investigation workstation.

> **Important:** FraudGraph-AI is an offline, research-oriented analysis tool. It scores CSV files that you upload by hand. It does **not** connect to the Bitcoin network, does **not** monitor transactions in real time, and is **not** production-ready. Every score is a statistical risk estimate for human review, not proof of fraud.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Datasets](#datasets)
- [Technologies and Libraries](#technologies-and-libraries)
- [Project Architecture](#project-architecture)
- [Folder Structure](#folder-structure)
- [Dashboard Features](#dashboard-features)
- [Screenshots](#screenshots)
- [Models and Verified Evaluation Metrics](#models-and-verified-evaluation-metrics)
- [SHAP Explainability](#shap-explainability)
- [Installation and Setup (Windows)](#installation-and-setup-windows)
- [Running the Streamlit Application](#running-the-streamlit-application)
- [Running the Tests](#running-the-tests)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [Licence](#licence)
- [Dataset Attribution and Sources](#dataset-attribution-and-sources)
- [Documentation](#documentation)

---

## Problem Statement

Illicit activity is a very small fraction of Bitcoin transactions and public labels are incomplete or noisy. A fraud model is only useful to an investigator if:

1. Input data is validated strictly and consistently before it reaches the model.
2. Reported metrics reflect genuine held-out performance, including how the model behaves on future time periods.
3. Predictions can be inspected, filtered, exported and explained — not just displayed as a black-box score.

FraudGraph-AI addresses these points with a validated inference pipeline, per-dataset metadata that records the exact evaluation results, and a dashboard built around investigation workflows.

## Objectives

- Provide a single, validated path for loading model artifacts and scoring CSV inputs for more than one dataset.
- Reject invalid inputs (missing, extra, non-numeric, NaN or infinite feature values) with clear error messages instead of silently producing numbers.
- Keep every model's schema, threshold, labels and held-out metrics in machine-readable metadata.
- Offer per-row and global SHAP explanations for model decisions.
- Present results in a Streamlit workstation with search, filtering, sorting and CSV export.
- Report limitations and weak results honestly rather than hiding them.

---

## Datasets

Both datasets are registered in `configs/datasets.json`, but the public configuration enables only **BitcoinHeist** (`default_dataset: "bitcoinheist"`). The **Elliptic** entry is registered with `enabled: false` and can be enabled locally after obtaining the dataset and supplying a compatible model under the dataset's licence.

Raw datasets are large and are **not** committed to the repository. In the public repository the dashboard runs on the bundled BitcoinHeist model artifact, its metadata and user-uploaded CSVs. The Elliptic model artifact (`models/fraud_detection_rf.pkl`) and the Elliptic regression fixtures are **not distributed**.

### 1. Elliptic Bitcoin Transactions (`elliptic`, disabled by default)

- **Public-release status:** disabled in `configs/datasets.json`. The Elliptic model artifact and Elliptic regression fixtures are not distributed. The evaluation numbers below are historical local results recorded during development, not results from a downloadable public artifact. See [Enabling Elliptic Locally (Optional)](#enabling-elliptic-locally-optional).
- Bitcoin transaction records with an illicit/licit label per transaction.
- **Input schema:** exactly 166 numeric features — `time_step` and `feature_1` … `feature_165`. Optional identifier/label columns `txId` and `class` are accepted and excluded from the model. Graph-degree columns are not part of this model and are rejected as unknown columns.
- **Target:** `1 = Illicit`, `2 = Licit`. Rows labelled `unknown` are excluded from training.
- **Temporal splits used for evaluation:** fit on time steps 1–34 (29,894 rows), validation on time steps 35–41 (7,829 rows), test on time steps 42–49 (8,841 rows).
- **Default threshold:** `0.90`.
- **Source:** Elliptic Data Set (Kaggle). See [Dataset Attribution and Sources](#dataset-attribution-and-sources).

### 2. BitcoinHeist Ransomware Addresses (`bitcoinheist`, public default)

- UCI Machine Learning Repository dataset ID 526: Bitcoin address behaviour aggregated into 24-hour windows, 2011–2018.
- **Raw data shape:** 2,916,697 rows, 2,631,095 unique addresses, 10 columns (`address`, `year`, `day`, `length`, `weight`, `count`, `looped`, `neighbors`, `income`, `label`). One row is an address in one day window, not a single transaction.
- **Input schema:** six numeric features — `length`, `weight`, `count`, `looped`, `neighbors`, `income`. Optional columns `address`, `year`, `day`, `label` are accepted and excluded from the model.
- **Target:** derived binary `is_ransomware` — `white` maps to `0` ("Not labelled as ransomware"), any of the 28 ransomware-family labels maps to `1` ("Ransomware-associated"). `white` means "not known to be ransomware", not "proven legitimate".
- **Temporal splits:** train 2011–2015 (1,837,577 rows, 22,293 positive), validation 2016 (380,631 rows, 15,631 positive), test 2017–2018 (698,489 rows, 3,489 positive). 2018 has only 3 positive rows, so 2017 and 2018 are combined for testing.
- **Default threshold:** `0.7012923701753254`, selected on validation data by maximum F1 only (the test split was untouched during selection).
- **Source:** UCI Machine Learning Repository. See [Dataset Attribution and Sources](#dataset-attribution-and-sources).

---

## Technologies and Libraries

Core stack (versions verified in the local development environment):

| Layer | Technology |
|---|---|
| Language | Python 3.13.5 |
| Dashboard | Streamlit 1.67.0, custom CSS theme (`.streamlit/config.toml`) |
| Data handling | pandas 3.1.1, NumPy 2.5.5 |
| Classical ML | scikit-learn 1.9.1 (`RandomForestClassifier`, `HistGradientBoostingClassifier`) |
| Model persistence | joblib 1.6.0 |
| Explainability | SHAP 0.54.1 (`TreeExplainer`) |
| Tests | Python standard library `unittest` (139 test cases discovered; in the full local development checkout with Elliptic disabled, 124 passed and 15 skipped; see [Running the Tests](#running-the-tests)), no test framework dependency |
| Exploration | Jupyter notebook (`notebooks/01_data_exploration.ipynb`) with matplotlib and seaborn |

`requirements.txt` lists the project's dependencies as currently declared in the repository. Note that it is broader than the runtime stack above (it includes packages intended for exploration or planned phases) and is not version-pinned.

---

## Project Architecture

```text
configs/datasets.json
        │
        ▼
src/datasets/registry.py        DatasetRegistry → resolves dataset_id to paths
        │
        ▼
src/models/bundle.py            ModelBundle ← models/<dataset>/metadata.json
        │                       (schema rules, threshold, labels, metrics, limitations)
        ▼
src/models/predictor.py         predict_with_bundle()
        │                       ├─ validates estimator contract
        │                       ├─ validates & reorders CSV columns (src/features/schema.py)
        │                       └─ scores positive-class probability at threshold
        ▼
src/dashboard.py                dataset asset loading, display frame, metric rows
        │
        ├──► app/streamlit_app.py      4-tab Streamlit workstation
        │
        └──► src/explainability.py     SHAP per-row and global explanations
```

Key ideas:

- **One generic inference path.** Both datasets flow through `predict_with_bundle()`. Model-specific behaviour (feature names, labels, score column, threshold) comes from metadata rather than hard-coded branches.
- **Metadata is the source of truth.** Each model has a `metadata.json` validated by `ModelBundle.from_dict()` (path-traversal guards, threshold bounds, feature-count checks, label consistency).
- **Strict schema validation.** `validate_features()` rejects non-DataFrame input, empty tables, duplicate columns, missing/unknown columns, booleans, non-numeric values, and NaN/Inf values, then reorders columns to the model's exact feature order.
- **Explainability is optional and isolated.** `shap` is imported lazily; if SHAP is unavailable or fails, predictions still work and the UI shows a clear message.

---

## Folder Structure

```text
FraudGraph-AI/
├── .gitignore
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml                 # Dark forensics theme and minimal toolbar
├── app/
│   └── streamlit_app.py            # Streamlit dashboard (dataset selector + 4 tabs)
├── configs/
│   └── datasets.json               # Dataset registry (registry_version 1)
├── models/
│   ├── fraud_detection_rf.pkl      # Elliptic RandomForestClassifier (not distributed; local-only, gitignored)
│   ├── elliptic/
│   │   └── metadata.json           # Elliptic bundle metadata (public; dataset disabled by default)
│   └── bitcoinheist/
│       ├── bitcoinheist_rf.pkl     # BitcoinHeist HistGradientBoosting baseline (bundled with the repository)
│       ├── metadata.json
│       └── metrics.json            # Training run record (params, timings, metrics)
├── src/
│   ├── config.py                   # Legacy Elliptic constants
│   ├── dashboard.py                # Dataset asset loading, scoring helpers, metric rows
│   ├── explainability.py           # SHAP individual and global explanations
│   ├── datasets/
│   │   ├── __init__.py
│   │   ├── registry.py             # Dataset registry loader
│   │   └── bitcoinheist.py         # Raw data validation, label mapping, temporal split
│   ├── features/
│   │   └── schema.py               # Feature-name extraction and input validation
│   └── models/
│       ├── bundle.py               # ModelBundle metadata/artifact contract
│       ├── predictor.py            # predict_with_bundle() and legacy Elliptic helpers
│       └── train_bitcoinheist.py   # Reproducible BitcoinHeist baseline training script
├── tests/
│   ├── fixtures/                   # Regression CSVs: BitcoinHeist included; Elliptic fixtures are local-only (not distributed)
│   ├── test_schema.py
│   ├── test_predictor.py
│   ├── test_generic_prediction.py
│   ├── test_bundle.py
│   ├── test_registry.py
│   ├── test_estimator_contract.py
│   ├── test_dashboard.py
│   ├── test_elliptic_regression.py
│   ├── test_explainability.py
│   ├── test_bitcoinheist_data.py
│   ├── test_bitcoinheist_registry.py
│   └── test_bitcoinheist_training.py
├── notebooks/
│   └── 01_data_exploration.ipynb   # Elliptic exploratory analysis
├── docs/
│   ├── phase0_baseline.md          # Historical local Elliptic model hash, fixture summary, initial test record
│   ├── phase3a_bitcoinheist.md     # BitcoinHeist ingestion, profile, split decisions
│   └── phase3b_bitcoinheist.md     # BitcoinHeist baseline training and metrics
└── data/                           # Not committed (gitignored)
    ├── raw/                        # Elliptic and BitcoinHeist raw files
    └── processed/
```

---

## Dashboard Features

The Streamlit app (`app/streamlit_app.py`) is an investigation workstation with a dark graphite, forensics-inspired theme. The registry supports multiple datasets; in the public configuration only **BitcoinHeist** is enabled, so it is the default and only option until another dataset is enabled locally.

- **Dataset selector** in the main panel above the four tabs. It lists the datasets enabled in `configs/datasets.json` — by default only BitcoinHeist; when the Elliptic bundle is enabled locally, both appear. Each dataset's bundle, estimator and feature schema are loaded once and cached with `st.cache_resource`.
- **Masthead status strip** showing the active dataset, model artifact, input schema size, threshold and last file scored.

### Tab 01 · Overview

- Dataset dossier: display name, target, class labels, estimator type, artifact path, configuration, fitted record counts, input schema, preprocessing notes, decision rule and label notes.
- Held-out evaluation metrics read directly from the dataset metadata (test PR-AUC, validation PR-AUC, precision/recall/F1, confusion matrix, split sizes, threshold selection note).
- Per-dataset limitations and a session-state / workflow panel.

### Tab 02 · Analysis

- CSV upload with meaningful parse-error messages (empty file, malformed CSV, encoding errors, validation errors).
- Adjustable decision threshold slider, defaulting to each dataset's metadata threshold.
- **Run analysis** button; input-contract panel describing the accepted CSV shape for the active dataset.
- Scored results are stored per dataset in session state so switching datasets (when more than one is enabled) does not lose work.

### Tab 03 · Results

- Status strip: source file, record count, threshold, flagged / not flagged, cleared, scored-at timestamp.
- Search across row number, identifier and display columns.
- Filter by prediction label (all / positive only / negative only).
- Sort by score ascending, descending or original order.
- Results table with configured columns and a **CSV download** of the current view.

### Tab 04 · Explainability

- Scale notice explaining which SHAP scale the active dataset uses.
- **Individual explanation:** choose any scored row (ordered by score) and view its base value, predicted probability, and per-feature SHAP contributions sorted by absolute SHAP value.
- **Overall feature importance:** bounded-sample mean absolute SHAP values, top 20 features shown by default.
- Explanations are computed on demand and cached in session state; failures are shown as warnings without affecting predictions.

---

## Screenshots

> Placeholder — screenshots are not included in the repository yet. Add your own captures under `docs/screenshots/` and reference them here.

| View | Suggested filename | What to capture |
|---|---|---|
| Overview tab | `docs/screenshots/overview.png` | Dataset dossier and held-out metrics for the active dataset (BitcoinHeist in the public default) |
| Analysis tab | `docs/screenshots/analysis.png` | CSV upload, threshold slider and input contract |
| Results tab | `docs/screenshots/results.png` | Scored results with search, filter and sort applied |
| Explainability tab | `docs/screenshots/explainability.png` | Per-row SHAP contributions and global feature importance |

---

## Models and Verified Evaluation Metrics

All numbers below are taken from `models/elliptic/metadata.json`, `models/bitcoinheist/metadata.json` and `models/bitcoinheist/metrics.json`.

**Artifact availability in the public repository:** only the BitcoinHeist artifact (`models/bitcoinheist/bitcoinheist_rf.pkl`) is distributed. The Elliptic artifact (`models/fraud_detection_rf.pkl`) and the Elliptic regression fixtures are not distributed; the Elliptic metrics below are historical local evaluation results recorded during development, kept for transparency.

### Elliptic Bitcoin Transactions — RandomForestClassifier (historical local baseline; artifact not distributed)

- **Artifact (not distributed):** `models/fraud_detection_rf.pkl` is a local-only artifact ignored by `.gitignore`. Its historical SHA-256 is `cb5bfe868c0a04e3523e24c38fa04f5c43d19b2676f99d94c0d87543539c4314`. To use Elliptic locally, obtain the dataset under its licence and supply a compatible model as described in [Enabling Elliptic Locally (Optional)](#enabling-elliptic-locally-optional).
- **Configuration:** scikit-learn `RandomForestClassifier`, 200 trees, `class_weight="balanced"`; 166 numeric input features; positive class `1` (Illicit).
- **Decision rule:** flag as Illicit when `P(Illicit) >= 0.90` (adjustable in the dashboard).

| Split | Time steps | Rows | PR-AUC |
|---|---|---|---:|
| Fit | 1–34 | 29,894 | — |
| Validation | 35–41 | 7,829 | 0.9306 |
| Test | 42–49 | 8,841 | **0.5534** |

**Test-set results at threshold 0.90:**

| Metric | Value |
|---|---:|
| Accuracy | 97.1% |
| Illicit precision | 0.99 |
| Illicit recall | 0.38 |
| Illicit F1 | 0.54 |
| Confusion matrix | TP 153 · FP 1 · FN 255 · TN 8,432 |

**Interpretation (historical local evaluation):** at the default threshold the model is very precise but misses most illicit transactions (recall 0.38, 255 false negatives). Validation PR-AUC (0.9306) is far higher than test PR-AUC (0.5534), which shows strong temporal distribution shift. The high accuracy is dominated by the licit class.

### BitcoinHeist Ransomware Addresses — HistGradientBoostingClassifier (bundled public baseline)

- **Artifact (distributed):** `models/bitcoinheist/bitcoinheist_rf.pkl` is included in the public repository (SHA-256 `7a85fc38eea46924598020283f1030e93237331b11a658b43e3581068ae25d73`). The filename is historical — the model is a `HistGradientBoostingClassifier`, not a RandomForest.
- **Configuration:** `loss="log_loss"`, `learning_rate=0.1`, `max_iter=200`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `l2_regularization=0.0`, `early_stopping=False`, `class_weight="balanced"`, `random_state=42`. Training took 26.48 s and peaked at 977.6 MB working set.
- **Features:** six numeric address-day features (`length`, `weight`, `count`, `looped`, `neighbors`, `income`); `address`, `year`, `day` and `label` are excluded from the model.
- **Threshold:** `0.7012923701753254`, chosen on the 2016 validation split by maximum F1. The 2017–2018 test split was used only for the final evaluation.

| Split | Years | Rows | Ransomware-associated (prevalence) |
|---|---|---:|---:|
| Train | 2011–2015 | 1,837,577 | 22,293 (1.21%) |
| Validation | 2016 | 380,631 | 15,631 (4.11%) |
| Test | 2017–2018 | 698,489 | 3,489 (0.50%) |

| Metric (at threshold 0.7013) | Validation (2016) | Test (2017–2018) |
|---|---:|---:|
| Precision | 0.0843 | **0.0025** |
| Recall | 0.1722 | **0.0341** |
| F1 | 0.1131 | **0.0047** |
| PR-AUC | 0.0645 | **0.0057** |
| Confusion matrix | TN 335,755 · FP 29,245 · FN 12,940 · TP 2,691 | TN 647,769 · FP 47,231 · FN 3,370 · TP 119 |

> **Warning — research baseline only.** BitcoinHeist currently has **very poor out-of-time test performance**. Test PR-AUC (0.0057) is close to the 0.50% test prevalence, precision is 0.0025 (about 397 false positives for every true positive), and recall is 0.0341. This model is included as an honest temporal-generalization baseline for research and learning; it is **not** a reliable production detector and its flags must not be used to make decisions about real addresses.

**Why the results are weak:** severe class imbalance (1.42% positive overall), a noisy negative label (`white` means "not known to be ransomware"), strong temporal drift between years (prevalence 1.21% → 4.11% → 0.50%; the test period is dominated by a different ransomware family mix), and shared addresses across the year-based splits (7,696 addresses appear in more than one split, covering 30,415 rows or 1.04% of the data).

---

## SHAP Explainability

`src/explainability.py` uses SHAP's `TreeExplainer` to explain tree-based models without changing predictions or thresholds.

**Purpose**

- **Per-row explanation:** shows which features pushed an individual scored record towards or away from the positive class, with the raw feature value, SHAP value and direction. This helps an investigator see *why* a transaction or address was flagged.
- **Global feature importance:** mean absolute SHAP value per feature across a bounded sample, showing which inputs drive the model overall.

**Implementation details**

- Scale is dataset-aware and labeled in the UI: the Elliptic model explains on the **probability scale**, while the BitcoinHeist model explains on the **log-odds (raw margin) scale**.
- Explanations are computed only on demand, cached per model instance and keyed in session state per dataset.
- Sampling is bounded — 50 rows for Elliptic and 200 rows for BitcoinHeist — so global explanations stay responsive.
- `shap` is imported lazily; if it is unavailable or an explanation fails, scoring continues to work and the dashboard reports the problem.

SHAP explains how the model produced its score. It does not make the score correct, and it is not evidence of wrongdoing.

---

## Installation and Setup (Windows)

Tested on Windows with Python 3.13.5.

**Prerequisites**

- Python 3.13.x installed and available as `py` or `python`.
- PowerShell or Command Prompt.

**Steps**

```powershell
# 1. Open the project folder
cd "C:\path\to\FraudGraph-AI"

# 2. Create a virtual environment
py -3.13 -m venv .venv

# 3. Activate it
.\.venv\Scripts\Activate.ps1
# If script execution is blocked, run once for this session:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
# Or in Command Prompt:
#   .venv\Scripts\activate.bat

# 4. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Notes**

- **BitcoinHeist (public default):** the trained model artifact `models/bitcoinheist/bitcoinheist_rf.pkl` and its metadata are bundled with the repository, so no training step is required to launch the dashboard.
- **Elliptic (optional, not distributed):** the trained model artifact `models/fraud_detection_rf.pkl` and the Elliptic regression fixtures are not included in the public repository and are ignored by `.gitignore`. The Elliptic registry entry is disabled by default; see [Enabling Elliptic Locally (Optional)](#enabling-elliptic-locally-optional) if you want to use it locally.
- Raw datasets are not required to run the BitcoinHeist dashboard or the test suite.
- To retrain the BitcoinHeist baseline, download `BitcoinHeistData.csv` from UCI into `data/raw/bitcoinheist/` (see [Dataset Attribution and Sources](#dataset-attribution-and-sources)), then run:

  ```powershell
  python -m src.models.train_bitcoinheist
  ```

### Enabling Elliptic Locally (Optional)

The Elliptic dataset is governed by its own licence (see [Dataset Attribution and Sources](#dataset-attribution-and-sources)), and the Elliptic model artifact and Elliptic regression fixtures are not distributed with this repository. To enable Elliptic in a local checkout:

1. Obtain the Elliptic Data Set from its official source under the dataset's licence.
2. Supply a compatible model artifact at `models/fraud_detection_rf.pkl` that matches `models/elliptic/metadata.json`: 166 numeric features (`time_step`, `feature_1` … `feature_165`), classes `1` and `2` with probability output, and the recorded score column `Illicit_Probability`. The original local baseline was a 200-tree balanced `RandomForestClassifier`; the project notebook records that local training, but no Elliptic training script is distributed.
3. In `configs/datasets.json`, set `"enabled": true` for `"elliptic"` (and optionally set `"default_dataset": "elliptic"`), then restart the dashboard. Both datasets will then appear in the selector.
4. The Elliptic regression tests additionally expect local fixture CSVs at `tests/fixtures/elliptic_regression.csv` and `tests/fixtures/elliptic_regression_expected.csv`. These Elliptic-derived files are not distributed; do not commit them (`.gitignore` already excludes them).

Do not redistribute the Elliptic model artifact, Elliptic-derived fixtures, or dataset rows unless the dataset's licence permits it.

---

## Running the Streamlit Application

From the project root, with the virtual environment active:

```powershell
streamlit run app/streamlit_app.py
```

Alternative if the `streamlit` executable is not on the PATH:

```powershell
python -m streamlit run app/streamlit_app.py
```

Streamlit opens the app in your browser (default `http://localhost:8501`). The dataset selector is in the main panel above the tabs; in the public configuration **BitcoinHeist** is selected by default. Open **02 · Analysis**, upload a CSV matching the active dataset's input schema, adjust the threshold if desired, and click **Run analysis**.

### Input CSV examples

- **Elliptic (only when enabled locally):** 166 feature columns (`time_step`, `feature_1` … `feature_165`) plus optional `txId` and `class`. No Elliptic sample CSV is distributed; build an input CSV from the dataset under its licence. The Elliptic regression fixture is local-only and not part of the public repository.
- **BitcoinHeist:** six feature columns (`length`, `weight`, `count`, `looped`, `neighbors`, `income`) plus optional `address`, `year`, `day`, `label`. A small example is in `tests/fixtures/bitcoinheist_regression.csv`; its rows are extracted from the original UCI BitcoinHeist dataset (CC BY 4.0 — see [Dataset Attribution and Sources](#dataset-attribution-and-sources)).

---

## Running the Tests

The test suite uses Python's built-in `unittest` and needs no extra packages:

```powershell
python -m unittest discover -s tests
```

Current suite size: **12 test modules, 139 test cases discovered**. In the full local development checkout with the public configuration (Elliptic disabled), the run reports **135 tests run: 124 passed, 11 skipped**, with no failures or errors. The four-test Elliptic regression class is additionally skipped at class setup; `unittest` collapses it into one class-level skip entry (`OK (skipped=12)`), so 15 of the 139 discovered cases are skipped in total. Coverage includes feature-schema validation, prediction and threshold rules, estimator/metadata contracts, dataset registry loading, dashboard helpers, recorded regression fixtures, BitcoinHeist ingestion/training logic and SHAP explainability.

Elliptic-specific tests skip cleanly when the Elliptic integration is disabled or the required local model artifact and regression fixtures are missing; they run when the registry entry is enabled and those assets are supplied locally (see [Enabling Elliptic Locally (Optional)](#enabling-elliptic-locally-optional)). The BitcoinHeist tests and the bundled BitcoinHeist fixture run as distributed.

To avoid writing bytecode files during a run, use `python -B -m unittest discover -s tests`.

---

## Limitations and Responsible Use

- **Offline batch tool only.** The system scores uploaded CSV files. It does not fetch, monitor or stream blockchain data and is not a real-time fraud-detection service.
- **Not production-ready.** Both models are small research baselines on public datasets; neither has been validated on live data, and no calibration or operating-procedure guarantees are provided.
- **Scores are risk estimates, not verdicts.** A high score is a reason for human review, not evidence that an address, transaction or person is involved in crime. Do not use outputs to accuse, freeze or report anyone.
- **Elliptic — temporal distribution shift and low recall.** Validation PR-AUC (0.9306) drops to test PR-AUC (0.5534) on later time steps. At the default threshold of 0.90, illicit recall is only 0.38 (255 of 408 illicit test transactions are missed) even though precision is 0.99; lowering the threshold trades precision for recall. Overall accuracy (97.1%) is dominated by the licit class and is misleading on its own. Graph-degree features are not used by this model.
- **Elliptic — feature-timing caveat.** The dataset's 166 features include one-hop forward and backward neighbourhood aggregates, so some aggregated features may contain information that was not available at the transaction's original time. As noted on the dataset's official Kaggle page, results using the full 166-feature set should therefore be treated as an upper bound rather than an estimate of real-time detection performance.
- **BitcoinHeist — very poor out-of-time performance.** As described above, test PR-AUC is 0.0057, precision 0.0025, recall 0.0341 and F1 0.0047. It is a research baseline showing how badly the model degrades under temporal drift, not a detector.
- **BitcoinHeist — label and split caveats.** The negative label `white` is a noisy proxy; addresses are shared across year-based splits; class imbalance is severe (1.42% positive).
- **SHAP scale differs by dataset.** Elliptic explanations use the probability scale; BitcoinHeist explanations use log-odds. The dashboard labels this, but values are not directly comparable across datasets.
- **No input pre-processing pipeline.** Both models expect model-ready numeric features (`input_mode: "model_ready"`); raw CSV feature engineering is out of scope.

---

## Licence

The original FraudGraph-AI source code and project documentation authored for this repository are licensed under the [MIT License](LICENSE), copyright (c) 2026 Sudharsan S.

Third-party datasets, including Elliptic and BitcoinHeist, remain subject to their own licences and terms. Third-party assets, dataset-derived fixtures and model artefacts are not automatically covered by the project's MIT licence.

- **Elliptic:** materials remain subject to the Elliptic Data Set licence (CC BY-NC-ND 4.0). The Elliptic model artifact and Elliptic-derived fixtures are not distributed in this repository.
- **BitcoinHeist:** materials remain subject to the UCI BitcoinHeist Ransomware Address Dataset licence and terms (CC BY 4.0, attribution required). The bundled BitcoinHeist regression fixtures are included under those terms, and the bundled BitcoinHeist model artefact is dataset-derived and is not automatically covered by the MIT License.

Users must check the applicable licence and terms before obtaining, using or redistributing any third-party dataset, dataset-derived fixture, model artefact or other third-party material. See [Dataset Attribution and Sources](#dataset-attribution-and-sources) for sources, citations and attribution.

---

## Dataset Attribution and Sources

### Elliptic Data Set

- **Source:** Elliptic Data Set, Kaggle — <https://www.kaggle.com/datasets/ellipticco/elliptic-data-set>
- **Licence:** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0), as stated on the dataset page.
- **Citations (from the dataset page):**
  - Elliptic, www.elliptic.co.
  - M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, C. E. Leiserson, "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics", KDD '19 Workshop on Anomaly Detection in Finance, August 2019, Anchorage, AK, USA.
- **Redistribution:** the Elliptic model artifact (`models/fraud_detection_rf.pkl`) and the Elliptic regression fixtures are not distributed in this repository; dataset rows are not redistributed.

### BitcoinHeist Ransomware Address Dataset

- **Source:** UCI Machine Learning Repository, dataset ID 526 — <https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset>
- **Download URL used:** <https://archive.ics.uci.edu/static/public/526/bitcoinheistransomwareaddressdataset.zip>
- **DOI:** 10.24432/C5BG8V
- **Licence:** CC BY 4.0 (attribution required).
- **Citation:** Akcora, C. G., Li, Y., Gel, Y. R., and Kantarcioglu, M. "BitcoinHeist: Topological Data Analysis for Ransomware Detection on the Bitcoin Blockchain." IJCAI-PRICAI 2020.
- **Regression fixture provenance:** `tests/fixtures/bitcoinheist_regression.csv` contains 12 rows extracted from the original UCI `BitcoinHeistData.csv` (addresses, day-window features and source labels); `tests/fixtures/bitcoinheist_regression_expected.csv` records the bundled model's predictions for those rows. Both files are included under the dataset's CC BY 4.0 licence with the attribution above.
- Raw file sizes and SHA-256 hashes are recorded in `docs/phase3a_bitcoinheist.md`.

Raw dataset files are not redistributed in this repository. Download them from the original sources above and place them under `data/raw/`.

---

## Documentation

- [`docs/phase0_baseline.md`](docs/phase0_baseline.md) — historical local model hash, Elliptic fixture summary and historical test record; individual Elliptic fixture and prediction records are intentionally omitted (the Elliptic model artifact and fixtures are not distributed).
- [`docs/phase3a_bitcoinheist.md`](docs/phase3a_bitcoinheist.md) — BitcoinHeist source, data profile, split decisions and leakage analysis.
  (Note: this document was written before training; the current deployed threshold is `0.7012923701753254` as recorded in `models/bitcoinheist/metadata.json` and `docs/phase3b_bitcoinheist.md`.)
- [`docs/phase3b_bitcoinheist.md`](docs/phase3b_bitcoinheist.md) — BitcoinHeist baseline training configuration, threshold selection and metrics.
