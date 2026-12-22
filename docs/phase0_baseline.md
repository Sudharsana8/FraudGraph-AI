# Phase 0 Baseline Record

Date: 2026-12-18
Repository: FraudGraph-AI
Python environment: `.venv/Scripts/python.exe` (Python 3.13.5)

> **Public-release note:** This document is a historical record from the original local development environment. The Elliptic model artifact (`models/fraud_detection_rf.pkl`) and the Elliptic regression fixtures described below are **not distributed** with the public repository and are ignored by `.gitignore`. Individual Elliptic transaction examples and dataset-derived fixture records are intentionally omitted from this public documentation because the Elliptic dataset and its applicable licence restrict redistribution. The model hash and fixture summary are historical local records; they cannot be reproduced from a public clone without obtaining the dataset locally under its licence and supplying a compatible model artifact.

## Model hash (historical local artifact)

Command:

```text
sha256sum models/fraud_detection_rf.pkl
```

- Before Phase 0/1 work: `cb5bfe868c0a04e3523e24c38fa04f5c43d19b2676f99d94c0d87543539c4314`
- After Phase 1 work: `cb5bfe868c0a04e3523e24c38fa04f5c43d19b2676f99d94c0d87543539c4314`

The existing model file was not changed. This hash identifies the historical local artifact only; the file is not included in the public repository.

## Elliptic regression fixture (historical local record; not distributed)

The original local development checkout used two local-only Elliptic-derived regression CSVs: `tests/fixtures/elliptic_regression.csv` (a 10-row fixture with 5 rows from source class `1`/Illicit and 5 rows from source class `2`/Licit) and `tests/fixtures/elliptic_regression_expected.csv` (the matching expected outputs recorded with the historical local model at the default threshold `0.90`).

These fixture files were local-only developmental records and are **not distributed** with the public repository; they are ignored by `.gitignore`. Their individual transaction identifiers, feature values, labels paired with individual records and expected outputs are intentionally omitted from this public documentation because the Elliptic dataset and its applicable licence restrict redistribution. The fixture checks cannot be reproduced from a public clone without obtaining the dataset locally under its licence and supplying a compatible local model artifact.

## Recorded predictions (historical local summary; individual records omitted)

The historical local baseline recorded predictions for the 10-row Elliptic fixture at the default threshold `0.90`. All 10 historical fixture rows were predicted with the same label as their source class (5 Illicit and 5 Licit). The individual transaction IDs, source classes, per-transaction predictions, labels and probabilities are intentionally omitted from this public documentation because the Elliptic dataset and its applicable licence restrict redistribution of dataset-derived records.

These were historical local results produced by the historical local model artifact over the local Elliptic fixture; they are not current production results and are not reproducible from the public repository alone. Aggregate historical evaluation metrics for the Elliptic baseline are documented in `README.md` and `models/elliptic/metadata.json`.

## Existing test suite before Phase 1

Command:

```text
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m unittest discover -s tests -v
```

Result: 30 tests ran, all passed, exit code 0.

## Test suite after Phase 0 and Phase 1

Result: 52 tests ran, all passed, exit code 0.

Breakdown:

- Existing Elliptic tests: 30
- New `tests/test_bundle.py`: 12
- New `tests/test_registry.py`: 10

## Constraints confirmed

- `src/models/predictor.py` was not modified.
- `app/streamlit_app.py` was not modified.
- `models/fraud_detection_rf.pkl` was not modified.
- `notebooks/01_data_exploration.ipynb` was not modified.
- No packages were installed.
- BitcoinHeist data was not downloaded.
