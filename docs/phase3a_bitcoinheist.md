# Phase 3A: BitcoinHeist Ingestion and Preprocessing

Date: 2026-12-19
Dataset: Bitcoin Heist Ransomware Address (UCI Machine Learning Repository, ID 526)

> **Historical-state notice:** This document records the pre-training Phase 3A state of the BitcoinHeist work. Statements below about the default dataset, threshold, absence of a model, and evaluation status describe the repository at that stage and are left unchanged as a historical record. For the current public configuration and completed model, see `README.md`, `models/bitcoinheist/metadata.json` and `models/bitcoinheist/metrics.json`; for training and final evaluation results, see `docs/phase3b_bitcoinheist.md`.

## Source and licence

- Dataset page: https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset
- Download URL used: https://archive.ics.uci.edu/static/public/526/bitcoinheistransomwareaddressdataset.zip
- Download date (UTC): 2026-12-19
- Licence: CC BY 4.0 (attribution required)
- DOI: 10.24432/C5BG8V
- Citation: Akcora, C. G., Li, Y., Gel, Y. R., and Kantarcioglu, M. BitcoinHeist: Topological Data Analysis for Ransomware Detection on the Bitcoin Blockchain. IJCAI-PRICAI 2020.

Note: the CDN link on the UCI page failed from this machine with an expired-certificate error in curl. The official archive.ics.uci.edu static URL downloaded the same ZIP successfully.

## Raw data preserved (not modified)

Folder: `data/raw/bitcoinheist/` (gitignored)

| File | Bytes | SHA-256 |
|---|---:|---|
| `bitcoinheistransomwareaddressdataset.zip` | 116,104,947 | `cdf3bb34199367b08285cf7f9c1db06c4a262d353aa596055e97db77f4514e5b` |
| `BitcoinHeistData.csv` (extracted) | 235,882,597 | `8ecc3744e444f35534a1bcabedc7a3b405fb5bbf41a752e51ee9a57987b8c438` |

The ZIP contains one file: `BitcoinHeistData.csv`.

## Verified data profile

- Rows: 2,916,697
- Columns: 10: `address`, `year`, `day`, `length`, `weight`, `count`, `looped`, `neighbors`, `income`, `label`
- Missing values: 0
- Duplicate rows: 0
- Duplicate `(address, year, day)` keys: 0
- Unique addresses: 2,631,095 (maximum 420 rows for one address)
- Years: 2011 to 2018; day range: 1 to 365
- Labels: 29 distinct values (28 ransomware family labels plus `white`)
- Feature values are finite and non-negative. `income` and `weight` are strongly skewed.
- Row meaning: one Bitcoin address observed in one 24-hour window, not one transaction.

## Class distribution and split decision

Binary target mapping:
- `white` -> 0, label `Not labelled as ransomware`
- any ransomware family -> 1, label `Ransomware-associated`

`white` means "not known to be ransomware". It is a sampled negative group and can contain undisclosed or unstudied ransomware. It is not proof of legitimate activity.

| Year | Rows | Ransomware-associated | Rate |
|---|---:|---:|---:|
| 2011 | 355,349 | 65 | 0.018% |
| 2012 | 365,714 | 714 | 0.195% |
| 2013 | 372,494 | 7,494 | 2.012% |
| 2014 | 375,319 | 10,319 | 2.749% |
| 2015 | 368,701 | 3,701 | 1.004% |
| 2016 | 380,631 | 15,631 | 4.107% |
| 2017 | 368,486 | 3,486 | 0.946% |
| 2018 | 330,004 | 3 | 0.001% |

2018 has only 3 positive rows, so it cannot be a separate test split. The chosen boundaries are:

- Train: 2011-2015 (`year <= 2015`)
- Validation: 2016 (`year == 2016`)
- Test: 2017-2018 (`year >= 2017`)

| Split | Years | Rows | Ransomware-associated | Rate |
|---|---|---:|---:|---:|
| Train | 2011-2015 | 1,837,577 | 22,293 | 1.213% |
| Validation | 2016 | 380,631 | 15,631 | 4.107% |
| Test | 2017-2018 | 698,489 | 3,489 | 0.500% |

## Repeated addresses across splits

Measured on the full dataset:

- Addresses that appear in more than one split: 7,696
- Rows for those addresses: 30,415 (1.04% of rows)
- Positive rows for those addresses: 738
- Pairwise address overlap: train-validation 4,718; train-test 1,282; validation-test 3,040

Implications: the year-based split prevents future data from entering training, but some addresses are observed in several time windows that cross split boundaries. Because there is no row-level overlap, this is not direct leakage. However, shared addresses can make test rows easier, because the model may learn patterns of an address seen in training without using the address identifier. The address column is excluded from features. Report metrics per split and treat test performance as an estimate for future rows of possibly seen addresses.

## Features and validation

Model features (six, all numeric): `length`, `weight`, `count`, `looped`, `neighbors`, `income`.
Excluded from features: `address` (identifier), `year` and `day` (split keys), `label` (target source).

Validation in `src/datasets/bitcoinheist.py` checks:
- exact expected columns and no duplicate columns
- non-empty DataFrame
- no missing values in any column
- string columns non-blank and not numeric/boolean
- integer `year` in 2011-2018 and integer `day` in 1-365
- numeric, finite, non-negative feature columns
- unique `(address, year, day)` rows
- labels are non-empty strings; mapping rejects missing, blank, numeric and non-string input

## Registry and metadata

- Added `bitcoinheist` to `configs/datasets.json`. `default_dataset` remains `elliptic`. (Historical Phase 3A state; in the public-release configuration `default_dataset` is `bitcoinheist` and the Elliptic entry is disabled. See `README.md`.)
- Added `models/bitcoinheist/metadata.json` with six features, binary classes, score column `Ransomware_Probability`, default threshold 0.5 and `input_mode: "model_ready"`.
- No model is trained in Phase 3A. The artifact `models/bitcoinheist/bitcoinheist_rf.pkl` is pending Phase 3B.
- `registry.get_bundle("bitcoinheist", validate_files=False)` returns the bundle. The default artifact validation raises "Model file not found" until the model exists.
- Elliptic model, Elliptic metadata and `app/streamlit_app.py` were not changed.

## Files

Created:
- `src/datasets/bitcoinheist.py`
- `models/bitcoinheist/metadata.json`
- `tests/test_bitcoinheist_data.py`
- `tests/test_bitcoinheist_registry.py`
- `docs/phase3a_bitcoinheist.md`

Modified:
- `configs/datasets.json`
- `tests/test_registry.py` (dataset list assertion only)

## Limitations

- Severe class imbalance: 1.42% positive overall.
- `white` is a noisy negative label and does not prove legitimate activity.
- Temporal drift: validation prevalence (4.11%) differs from training (1.21%) and test (0.50%).
- Shared addresses across splits (see above).
- Raw files are large and gitignored; reproduce them from the UCI source and check the hashes.
- No trained model, metrics or calibration exist yet.
