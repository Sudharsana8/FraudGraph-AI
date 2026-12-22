# Phase 3B: BitcoinHeist Baseline Model

Date: 2026-12-19
Command: `PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m src.models.train_bitcoinheist`

## Resources

- System: 12 logical CPUs, 16.89 GB RAM total, about 1.7 GB available before training.
- Training peaked at 977.6 MB working set by reading only the needed columns.
- Model fit: 26.48 s. Data load and split: 5.474 s. Total script: 37.812 s.

## Model and imbalance handling

- Algorithm: `HistGradientBoostingClassifier` (loss log_loss, learning_rate 0.1, max_iter 200, max_leaf_nodes 31, min_samples_leaf 20, early_stopping False, random_state 42).
- Imbalance: `class_weight="balanced"`.
- Features: `length`, `weight`, `count`, `looped`, `neighbors`, `income`.
- Splits are unchanged from Phase 3A: train 2011-2015 (1,837,577 rows, 22,293 positive), validation 2016 (380,631 rows, 15,631 positive), test 2017-2018 (698,489 rows, 3,489 positive).

## Threshold

- Selected on validation data only by maximum F1: `0.7012923701753254`.
- Test data was used only for the final evaluation after the threshold was fixed.

## Validation metrics (2016)

- Precision: 0.084262
- Recall: 0.172158
- F1: 0.113146
- PR-AUC: 0.064538
- Confusion matrix: TN 335755, FP 29245, FN 12940, TP 2691

## Test metrics (2017-2018)

- Precision: 0.002513
- Recall: 0.034107
- F1: 0.004681
- PR-AUC: 0.005728
- Confusion matrix: TN 647769, FP 47231, FN 3370, TP 119

Validation prevalence is 4.11% and test prevalence is 0.50%. Both PR-AUC values are close to prevalence, so this baseline has weak temporal generalization. Temporal drift is visible in the data. A historical local observation noted that the test period contained mostly the Cerber family; that family-mix note is not recorded in the aggregate metadata or metrics and should be read as an observation rather than a verified result. This is an honest baseline, not a production-ready detector. Splits were not changed and no sampling was hidden.

## Artifact

- Path: `models/bitcoinheist/bitcoinheist_rf.pkl` (registered path).
- Size: 729,552 bytes.
- SHA-256: `7a85fc38eea46924598020283f1030e93237331b11a658b43e3581068ae25d73`.
- Loads through `registry.get_bundle("bitcoinheist")` and `bundle.load_estimator()`.
- Metrics stored in `models/bitcoinheist/metrics.json` and in bundle metadata.

## Regression fixture

- `tests/fixtures/bitcoinheist_regression.csv` contains 12 rows extracted from the original UCI `BitcoinHeistData.csv` (CC BY 4.0, DOI 10.24432/C5BG8V; source link, licence and citation are recorded in `docs/phase3a_bitcoinheist.md`).
- `tests/fixtures/bitcoinheist_regression_expected.csv` records the bundled model's outputs for those rows.

## Tests

- `tests/test_bitcoinheist_training.py`: threshold selection, evaluation math, deterministic retraining, artifact contract, metadata threshold match, recorded regression fixture.
- `tests/test_bitcoinheist_registry.py`: updated missing-artifact test to verify the trained artifact loads.

## Not changed during Phase 3B

This section records what was untouched during Phase 3B only. It is not a statement about the current repository state after later public-release changes.

- Elliptic model, Elliptic metadata, Elliptic tests and fixtures.
- `app/streamlit_app.py`.
