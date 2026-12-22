import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.bitcoinheist import (
    BitcoinHeistDataError,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    add_target,
    load_raw_data,
    map_labels,
    select_features,
    split_address_overlap,
    temporal_split,
    validate_raw_data,
)


def make_row(**overrides):
    row = {
        "address": "addr1",
        "year": 2016,
        "day": 10,
        "length": 12,
        "weight": 0.5,
        "count": 3,
        "looped": 0,
        "neighbors": 2,
        "income": 100000000.0,
        "label": "white",
    }
    row.update(overrides)
    return row


def make_raw(rows=None):
    if rows is None:
        rows = [
            make_row(address="a1", year=2015, day=1, label="white"),
            make_row(address="a2", year=2015, day=2, label="princetonCerber"),
            make_row(address="a3", year=2016, day=3, label="white"),
            make_row(address="a4", year=2017, day=4, label="montrealLocky"),
            make_row(address="a5", year=2018, day=5, label="white"),
        ]
    return pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS))


class TestBitcoinHeistValidation(unittest.TestCase):
    def test_valid_raw_data_passes(self):
        self.assertIsNone(validate_raw_data(make_raw()))

    def test_non_dataframe_rejected(self):
        with self.assertRaises(TypeError):
            validate_raw_data([make_row()])

    def test_empty_frame_rejected(self):
        empty = pd.DataFrame(columns=list(EXPECTED_COLUMNS))
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(empty)

    def test_missing_and_unknown_columns_rejected(self):
        missing = make_raw().drop(columns=["weight"])
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(missing)
        extra = make_raw().assign(extra=1)
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(extra)

    def test_duplicate_columns_rejected(self):
        frame = make_raw()
        frame.columns = list(frame.columns[:-1]) + ["address"]
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(frame)

    def test_missing_value_in_each_column_rejected(self):
        for column in EXPECTED_COLUMNS:
            with self.subTest(column=column):
                frame = make_raw()
                if pd.api.types.is_integer_dtype(frame[column].dtype):
                    frame[column] = frame[column].astype("float64")
                frame.loc[0, column] = np.nan
                with self.assertRaises(BitcoinHeistDataError):
                    validate_raw_data(frame)

    def test_blank_address_and_label_rejected(self):
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(make_raw([make_row(address="  ")]))
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(make_raw([make_row(label=" ")]))

    def test_year_and_day_ranges_rejected(self):
        for bad_year in (2010, 2019):
            with self.assertRaises(BitcoinHeistDataError):
                validate_raw_data(make_raw([make_row(year=bad_year)]))
        for bad_day in (0, 366):
            with self.assertRaises(BitcoinHeistDataError):
                validate_raw_data(make_raw([make_row(day=bad_day)]))

    def test_non_integer_year_and_day_rejected(self):
        frame = make_raw()
        frame["year"] = frame["year"].astype("float64")
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(frame)
        frame = make_raw()
        frame["day"] = frame["day"].astype("float64")
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(frame)

    def test_invalid_feature_values_rejected(self):
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(make_raw([make_row(weight=-0.1)]))
        frame = make_raw()
        frame["weight"] = frame["weight"].astype("float64")
        frame.loc[0, "weight"] = np.inf
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(frame)
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(make_raw([make_row(count=True)]))
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(make_raw([make_row(income="100")]))

    def test_duplicate_address_year_day_rejected(self):
        rows = [make_row(address="dup", year=2016, day=10), make_row(address="dup", year=2016, day=10)]
        with self.assertRaises(BitcoinHeistDataError):
            validate_raw_data(make_raw(rows))

    def test_load_raw_data_reads_and_validates_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.csv"
            make_raw().to_csv(path, index=False)
            loaded = load_raw_data(path)
            self.assertEqual(tuple(loaded.columns), EXPECTED_COLUMNS)
            self.assertEqual(len(loaded), 5)
        with self.assertRaises(FileNotFoundError):
            load_raw_data(Path(tmp) / "missing.csv")


class TestBitcoinHeistLabelsAndFeatures(unittest.TestCase):
    def test_label_mapping(self):
        labels = pd.Series(["white", "princetonCerber", "montrealLocky", "White"])
        mapped = map_labels(labels)
        self.assertEqual(mapped.tolist(), [0, 1, 1, 0])
        self.assertEqual(str(mapped.dtype), "int64")
        self.assertEqual(list(mapped.index), list(labels.index))

    def test_invalid_labels_rejected(self):
        for values in (["white", None], ["white", "  "], [0, 1]):
            with self.subTest(values=values):
                with self.assertRaises(BitcoinHeistDataError):
                    map_labels(pd.Series(values))
        with self.assertRaises(TypeError):
            map_labels(["white"])
        with self.assertRaises(BitcoinHeistDataError):
            map_labels(pd.Series([], dtype="object"))

    def test_add_target_does_not_mutate_input(self):
        raw = make_raw()
        result = add_target(raw)
        self.assertNotIn(TARGET_COLUMN, raw.columns)
        self.assertEqual(result[TARGET_COLUMN].tolist(), [0, 1, 0, 1, 0])

    def test_select_features_excludes_identifiers_time_and_label(self):
        data = add_target(make_raw())
        features = select_features(data)
        self.assertEqual(tuple(features.columns), FEATURE_COLUMNS)
        for excluded in ("address", "year", "day", "label", TARGET_COLUMN):
            self.assertNotIn(excluded, features.columns)
        for column in FEATURE_COLUMNS:
            self.assertEqual(str(features[column].dtype), "float64")

    def test_select_features_rejects_bad_values(self):
        data = make_raw().drop(columns=["weight"])
        with self.assertRaises(BitcoinHeistDataError):
            select_features(data)
        data = make_raw([make_row(length=-1)])
        with self.assertRaises(BitcoinHeistDataError):
            select_features(data)
        data = make_raw()
        data.loc[0, "weight"] = np.nan
        with self.assertRaises(BitcoinHeistDataError):
            select_features(data)


class TestBitcoinHeistTemporalSplit(unittest.TestCase):
    def test_split_assigns_rows_by_year(self):
        data = add_target(make_raw())
        splits = temporal_split(data)
        self.assertEqual(set(splits), {"train", "validation", "test"})
        self.assertEqual(splits["train"]["year"].tolist(), [2015, 2015])
        self.assertEqual(splits["validation"]["year"].tolist(), [2016])
        self.assertEqual(splits["test"]["year"].tolist(), [2017, 2018])
        self.assertEqual(splits["train"]["is_ransomware"].tolist(), [0, 1])
        self.assertEqual(splits["validation"]["is_ransomware"].tolist(), [0])
        self.assertEqual(splits["test"]["is_ransomware"].tolist(), [1, 0])

    def test_split_is_chronological_and_disjoint(self):
        data = add_target(make_raw())
        splits = temporal_split(data)
        self.assertLess(
            int(splits["train"]["year"].max()),
            int(splits["validation"]["year"].min()),
        )
        self.assertLessEqual(
            int(splits["validation"]["year"].max()),
            int(splits["test"]["year"].min()),
        )
        self.assertLess(
            int(splits["validation"]["year"].max()),
            int(splits["test"]["year"].min()),
        )
        indices = [set(frame.index) for frame in splits.values()]
        self.assertEqual(sum(len(index) for index in indices), len(data))
        self.assertFalse(indices[0] & indices[1])
        self.assertFalse(indices[0] & indices[2])
        self.assertFalse(indices[1] & indices[2])

    def test_split_rejects_empty_split_and_bad_year(self):
        only_train = make_raw([make_row(year=2015, day=1)])
        with self.assertRaises(BitcoinHeistDataError):
            temporal_split(only_train)
        bad_year = make_raw()
        bad_year["year"] = bad_year["year"].astype("float64")
        with self.assertRaises(BitcoinHeistDataError):
            temporal_split(bad_year)
        with self.assertRaises(BitcoinHeistDataError):
            temporal_split(make_raw().drop(columns=["year"]))

    def test_split_preserves_original_index(self):
        data = add_target(make_raw())
        data.index = [10, 20, 30, 40, 50]
        splits = temporal_split(data)
        self.assertEqual(splits["train"].index.tolist(), [10, 20])
        self.assertEqual(splits["validation"].index.tolist(), [30])
        self.assertEqual(splits["test"].index.tolist(), [40, 50])

    def test_split_address_overlap(self):
        rows = [
            make_row(address="shared", year=2015, day=1, label="white"),
            make_row(address="only_train", year=2015, day=2, label="princetonCerber"),
            make_row(address="only_val", year=2016, day=3, label="white"),
            make_row(address="shared", year=2017, day=4, label="montrealLocky"),
            make_row(address="only_test", year=2018, day=5, label="white"),
        ]
        splits = temporal_split(add_target(make_raw(rows)))
        overlap = split_address_overlap(splits)
        self.assertEqual(
            overlap["pairwise"],
            {"train__validation": 0, "train__test": 1, "validation__test": 0},
        )
        self.assertEqual(overlap["multi_split_addresses"], 1)
        self.assertEqual(overlap["multi_split_rows"], 2)
        self.assertEqual(overlap["multi_split_positive_rows"], 1)

    def test_address_overlap_rejects_bad_input(self):
        with self.assertRaises(BitcoinHeistDataError):
            split_address_overlap({})
        with self.assertRaises(BitcoinHeistDataError):
            split_address_overlap({"train": pd.DataFrame({"x": [1]})})
