import pickle
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.snapshot import DatasetSnapshot

VALID_SHA256 = "0123456789abcdef" * 4


def make_tables():
    return {
        "transactions": pd.DataFrame(
            {
                "amount": [10.5, 20.0, 30.25],
                "label": ["legit", "review", "legit"],
            }
        ),
        "addresses": pd.DataFrame(
            {
                "address": ["addr-1", "addr-2"],
                "active": [True, False],
            }
        ),
    }


def make_snapshot(**overrides):
    values = {
        "tables": make_tables(),
        "primary_table": "transactions",
        "source_metadata": {
            "source_name": "synthetic.csv",
            "encoding": "utf-8",
        },
        "sha256": VALID_SHA256,
        "sampling_metadata": {
            "transactions": {
                "sampled": False,
                "loaded_rows": 3,
                "source_rows": 3,
            },
            "addresses": {
                "sampled": False,
                "loaded_rows": 2,
                "source_rows": 2,
            },
        },
    }
    values.update(overrides)
    return DatasetSnapshot(**values)


class TestDatasetSnapshot(unittest.TestCase):
    def test_valid_snapshot_construction(self):
        tables = make_tables()
        source_metadata = {"source_name": "synthetic.csv", "encoding": "utf-8"}
        sampling_metadata = {
            "transactions": {
                "sampled": False,
                "loaded_rows": 3,
                "source_rows": 3,
            },
            "addresses": {
                "sampled": False,
                "loaded_rows": 2,
                "source_rows": 2,
            },
        }

        snapshot = DatasetSnapshot(
            tables=tables,
            primary_table="transactions",
            source_metadata=source_metadata,
            sha256=VALID_SHA256,
            sampling_metadata=sampling_metadata,
        )

        self.assertEqual(snapshot.primary_table, "transactions")
        self.assertEqual(snapshot.sha256, VALID_SHA256)
        self.assertIsInstance(snapshot.tables, dict)
        self.assertIsInstance(snapshot.source_metadata, dict)
        self.assertIsInstance(snapshot.sampling_metadata, dict)
        self.assertEqual(snapshot.source_metadata, source_metadata)
        self.assertEqual(snapshot.sampling_metadata, sampling_metadata)
        self.assertEqual(set(snapshot.tables), {"transactions", "addresses"})
        for name, frame in tables.items():
            pd.testing.assert_frame_equal(snapshot.tables[name], frame)

    def test_sha256_accepts_uppercase_hexadecimal(self):
        sha256 = "ABCDEF0123456789" * 4

        snapshot = make_snapshot(sha256=sha256)

        self.assertEqual(snapshot.sha256, sha256)

    def test_empty_tables_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one table"):
            make_snapshot(tables={}, sampling_metadata={})

    def test_tables_must_be_a_dictionary(self):
        with self.assertRaisesRegex(TypeError, "tables must be a dictionary"):
            make_snapshot(tables=[("transactions", pd.DataFrame({"a": [1]}))])

    def test_invalid_table_values_rejected(self):
        invalid_tables = [
            None,
            {"amount": [1, 2]},
            [1, 2, 3],
            "not a dataframe",
        ]
        for invalid in invalid_tables:
            with self.subTest(table=invalid):
                with self.assertRaisesRegex(TypeError, "pandas DataFrame"):
                    make_snapshot(tables={"transactions": invalid})

    def test_table_names_must_be_non_empty_strings(self):
        for name in ("", "   ", 1, None):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "Table names"):
                    make_snapshot(
                        tables={name: pd.DataFrame({"a": [1]})},
                        sampling_metadata={name: {}},
                    )

    def test_missing_primary_table_rejected(self):
        with self.assertRaisesRegex(ValueError, "not in tables"):
            make_snapshot(primary_table="missing")

    def test_primary_table_must_be_a_non_empty_string(self):
        for primary_table in ("", "   ", None, 1):
            with self.subTest(primary_table=primary_table):
                with self.assertRaisesRegex(ValueError, "primary_table"):
                    make_snapshot(primary_table=primary_table)

    def test_source_metadata_must_be_a_dictionary(self):
        with self.assertRaisesRegex(
            TypeError, "source_metadata must be a dictionary"
        ):
            make_snapshot(source_metadata=["synthetic.csv"])

    def test_missing_sampling_metadata_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing sampling metadata"):
            make_snapshot(sampling_metadata={})

        partial = {"transactions": {"sampled": False}}
        with self.assertRaisesRegex(ValueError, "addresses"):
            make_snapshot(sampling_metadata=partial)

    def test_sampling_metadata_must_be_a_dictionary(self):
        with self.assertRaisesRegex(
            TypeError, "sampling_metadata must be a dictionary"
        ):
            make_snapshot(sampling_metadata=[{"sampled": False}])

        with self.assertRaisesRegex(
            TypeError, "Sampling metadata for table"
        ):
            make_snapshot(
                sampling_metadata={
                    "transactions": {"sampled": False},
                    "addresses": None,
                }
            )

    def test_invalid_sha256_rejected(self):
        invalid_hashes = [
            "",
            "a" * 63,
            "a" * 65,
            "g" * 64,
            " " + "a" * 64,
            None,
            123,
        ]
        for sha256 in invalid_hashes:
            with self.subTest(sha256=sha256):
                with self.assertRaisesRegex(
                    ValueError, "64-character hexadecimal"
                ):
                    make_snapshot(sha256=sha256)

    def test_frozen_attribute_reassignment(self):
        snapshot = make_snapshot()
        replacements = [
            ("tables", {}),
            ("primary_table", "addresses"),
            ("source_metadata", {}),
            ("sha256", "f" * 64),
            ("sampling_metadata", {}),
        ]

        for attribute, value in replacements:
            with self.subTest(attribute=attribute):
                with self.assertRaises(FrozenInstanceError):
                    setattr(snapshot, attribute, value)

    def test_identity_equality(self):
        snapshot = make_snapshot()
        same_content = make_snapshot()

        self.assertEqual(snapshot, snapshot)
        self.assertNotEqual(snapshot, same_content)
        self.assertIs(snapshot, snapshot)
        self.assertIsNot(snapshot, same_content)

    def test_snapshot_is_unhashable(self):
        snapshot = make_snapshot()

        with self.assertRaises(TypeError):
            hash(snapshot)

    def test_pickle_round_trip(self):
        snapshot = make_snapshot()

        restored = pickle.loads(pickle.dumps(snapshot))

        self.assertIsInstance(restored, DatasetSnapshot)
        self.assertEqual(restored.primary_table, snapshot.primary_table)
        self.assertEqual(restored.source_metadata, snapshot.source_metadata)
        self.assertEqual(restored.sha256, snapshot.sha256)
        self.assertEqual(restored.sampling_metadata, snapshot.sampling_metadata)
        self.assertEqual(set(restored.tables), set(snapshot.tables))
        for name, frame in snapshot.tables.items():
            pd.testing.assert_frame_equal(restored.tables[name], frame)


if __name__ == "__main__":
    unittest.main()
