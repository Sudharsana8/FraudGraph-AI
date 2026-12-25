import copy
import io
import json
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.csv_loader import CSV_TABLE_NAME, load_csv
from src.datasets.profiler import profile_snapshot
from src.datasets.snapshot import DatasetSnapshot

VALID_SHA256 = "a1" * 32


def make_snapshot(
    tables,
    *,
    primary_table=None,
    source_metadata=None,
    sampling_metadata=None,
):
    if primary_table is None:
        primary_table = next(iter(tables))
    if source_metadata is None:
        source_metadata = {"source_name": "synthetic.csv"}
    if sampling_metadata is None:
        sampling_metadata = {
            name: {
                "sampled": False,
                "source_rows": len(frame),
                "loaded_rows": len(frame),
                "strategy": "full",
            }
            for name, frame in tables.items()
        }
    return DatasetSnapshot(
        tables=tables,
        primary_table=primary_table,
        source_metadata=source_metadata,
        sha256=VALID_SHA256,
        sampling_metadata=sampling_metadata,
    )


class TestDatasetProfiler(unittest.TestCase):
    def assert_json_safe(self, value):
        if isinstance(value, dict):
            for key, item in value.items():
                self.assertIs(type(key), str)
                self.assert_json_safe(item)
        elif isinstance(value, list):
            for item in value:
                self.assert_json_safe(item)
        elif value is None or type(value) in (bool, str, int):
            return
        elif type(value) is float:
            self.assertTrue(math.isfinite(value))
        else:
            self.fail(f"Not JSON-safe: {type(value).__name__}: {value!r}")

    def test_profiles_loaded_csv_snapshot_without_modifying_inputs(self):
        raw = (
            b"id,amount,label,note\n"
            b"1,10.5,fraud,alpha\n"
            b"2,20,legit,\n"
            b"1,10.5,fraud,alpha\n"
        )
        snapshot = load_csv(io.BytesIO(raw), source_name="payments.csv")
        frame_before = snapshot.tables[CSV_TABLE_NAME].copy(deep=True)
        source_before = copy.deepcopy(snapshot.source_metadata)
        sampling_before = copy.deepcopy(snapshot.sampling_metadata)

        profile = profile_snapshot(snapshot)

        self.assertEqual(profile["primary_table"], CSV_TABLE_NAME)
        self.assertEqual(profile["sha256"], snapshot.sha256)
        self.assertEqual(
            profile["source_metadata"]["source_name"], "payments.csv"
        )
        self.assertIn("not confirmed labels", profile[
            "target_column_suggestion_note"
        ])
        self.assertEqual(set(profile["tables"]), {CSV_TABLE_NAME})

        table = profile["tables"][CSV_TABLE_NAME]
        self.assertEqual(table["row_count"], 3)
        self.assertEqual(table["column_count"], 4)
        self.assertEqual(table["duplicate_row_count"], 1)
        self.assertEqual(table["unique_row_count"], 2)
        self.assertEqual(table["statistics_scope"], "full_source")
        self.assertEqual(table["source_row_count"], 3)
        self.assertIs(table["sampling_metadata"]["sampled"], False)

        columns = {column["name"]: column for column in table["columns"]}
        self.assertEqual(list(columns), ["id", "amount", "label", "note"])
        for column in columns.values():
            self.assertEqual(column["dtype"], "str")
            self.assertEqual(column["missing_count"], 0)

        self.assertEqual(columns["amount"]["unique_value_count"], 2)
        self.assertEqual(columns["note"]["empty_count"], 1)
        self.assertEqual(columns["note"]["unique_value_count"], 2)
        self.assertEqual(
            columns["amount"]["numeric_statistics"]["count"], 3
        )
        self.assertAlmostEqual(
            columns["amount"]["numeric_statistics"]["min"], 10.5
        )
        self.assertAlmostEqual(
            columns["amount"]["numeric_statistics"]["max"], 20.0
        )
        self.assertAlmostEqual(
            columns["amount"]["numeric_statistics"]["mean"], 41.0 / 3
        )
        self.assertAlmostEqual(
            columns["amount"]["numeric_statistics"]["median"], 10.5
        )
        self.assertIsNone(columns["label"]["numeric_statistics"])
        self.assertIsNone(columns["note"]["numeric_statistics"])

        suggestions = table["target_column_suggestions"]
        self.assertEqual([item["column"] for item in suggestions], ["label"])
        self.assertIs(suggestions[0]["confirmed"], False)
        self.assertTrue(suggestions[0]["reasons"])

        pd.testing.assert_frame_equal(
            snapshot.tables[CSV_TABLE_NAME], frame_before
        )
        for value in snapshot.tables[CSV_TABLE_NAME]["amount"].tolist():
            self.assertIs(type(value), str)
        self.assertEqual(snapshot.source_metadata, source_before)
        self.assertEqual(snapshot.sampling_metadata, sampling_before)
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_sampled_and_full_source_scopes_are_identified(self):
        raw = (
            "id,value\n"
            + "".join(f"{index},v{index}\n" for index in range(10))
        ).encode("utf-8")

        sampled = load_csv(
            io.BytesIO(raw), source_name="sample.csv", max_rows=4
        )
        sampled_profile = profile_snapshot(sampled)
        sampled_table = sampled_profile["tables"][CSV_TABLE_NAME]
        self.assertEqual(sampled_table["row_count"], 4)
        self.assertEqual(sampled_table["statistics_scope"], "sampled")
        self.assertEqual(sampled_table["source_row_count"], 10)
        self.assertIs(sampled_table["sampling_metadata"]["sampled"], True)
        self.assertEqual(sampled_table["sampling_metadata"]["loaded_rows"], 4)
        self.assertEqual(sampled_table["sampling_metadata"]["source_rows"], 10)

        full = load_csv(
            io.BytesIO(raw), source_name="full.csv", max_rows=None
        )
        full_profile = profile_snapshot(full)
        full_table = full_profile["tables"][CSV_TABLE_NAME]
        self.assertEqual(full_table["row_count"], 10)
        self.assertEqual(full_table["statistics_scope"], "full_source")
        self.assertEqual(full_table["source_row_count"], 10)
        self.assertIs(full_table["sampling_metadata"]["sampled"], False)
        self.assert_json_safe(sampled_profile)
        self.assert_json_safe(full_profile)

    def test_profiles_every_table(self):
        transactions = pd.DataFrame(
            {"amount": ["10", "20"], "label": ["fraud", "legit"]}
        )
        addresses = pd.DataFrame({"address": ["a1", "a2", "a2"]})
        snapshot = make_snapshot(
            {"transactions": transactions, "addresses": addresses},
            primary_table="transactions",
        )

        profile = profile_snapshot(snapshot)

        self.assertEqual(profile["primary_table"], "transactions")
        self.assertEqual(
            set(profile["tables"]), {"transactions", "addresses"}
        )
        self.assertEqual(profile["tables"]["transactions"]["row_count"], 2)
        self.assertEqual(
            profile["tables"]["transactions"]["column_count"], 2
        )
        self.assertEqual(profile["tables"]["addresses"]["row_count"], 3)
        self.assertEqual(profile["tables"]["addresses"]["duplicate_row_count"], 1)
        self.assertEqual(
            profile["tables"]["addresses"]["columns"][0]["name"], "address"
        )
        self.assert_json_safe(profile)

    def test_empty_and_zero_column_tables_are_profiled_safely(self):
        empty = pd.DataFrame()
        empty_with_columns = pd.DataFrame(
            {
                "label": pd.Series(dtype="str"),
                "amount": pd.Series(dtype="float64"),
            }
        )
        zero_column_rows = pd.DataFrame(index=[0, 1])
        snapshot = make_snapshot(
            {
                "empty": empty,
                "empty_with_columns": empty_with_columns,
                "zero_column_rows": zero_column_rows,
            }
        )

        profile = profile_snapshot(snapshot)
        tables = profile["tables"]

        self.assertEqual(tables["empty"]["row_count"], 0)
        self.assertEqual(tables["empty"]["column_count"], 0)
        self.assertEqual(tables["empty"]["columns"], [])
        self.assertEqual(tables["empty"]["duplicate_row_count"], 0)
        self.assertEqual(tables["empty"]["target_column_suggestions"], [])

        typed = tables["empty_with_columns"]
        self.assertEqual(typed["row_count"], 0)
        self.assertEqual(typed["column_count"], 2)
        self.assertEqual(
            [column["name"] for column in typed["columns"]],
            ["label", "amount"],
        )
        for column in typed["columns"]:
            self.assertEqual(column["missing_count"], 0)
            self.assertEqual(column["empty_count"], 0)
            self.assertEqual(column["unique_value_count"], 0)
            self.assertIsNone(column["numeric_statistics"])
        self.assertEqual(
            [item["column"] for item in typed["target_column_suggestions"]],
            ["label"],
        )

        no_columns = tables["zero_column_rows"]
        self.assertEqual(no_columns["row_count"], 2)
        self.assertEqual(no_columns["column_count"], 0)
        self.assertEqual(no_columns["duplicate_row_count"], 0)
        self.assertEqual(no_columns["unique_row_count"], 2)
        self.assertEqual(no_columns["columns"], [])
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_missing_and_empty_values_are_counted_separately(self):
        mixed = pd.Series(
            ["alpha", "", None, float("nan"), pd.NA, "alpha", "  "],
            dtype=object,
        )
        all_missing = pd.Series(
            [None, float("nan"), pd.NA, pd.NaT],
            dtype=object,
        )
        snapshot = make_snapshot(
            {
                "mixed_values": pd.DataFrame({"mixed": mixed}),
                "all_missing": pd.DataFrame({"all_missing": all_missing}),
            }
        )

        profile = profile_snapshot(snapshot)
        columns = {
            column["name"]: column
            for column in profile["tables"]["mixed_values"]["columns"]
        }
        columns["all_missing"] = profile["tables"]["all_missing"][
            "columns"
        ][0]

        self.assertEqual(columns["mixed"]["missing_count"], 3)
        self.assertEqual(columns["mixed"]["empty_count"], 1)
        self.assertEqual(columns["mixed"]["unique_value_count"], 3)
        self.assertIsNone(columns["mixed"]["numeric_statistics"])
        self.assertEqual(columns["all_missing"]["missing_count"], 4)
        self.assertEqual(columns["all_missing"]["empty_count"], 0)
        self.assertEqual(columns["all_missing"]["unique_value_count"], 0)
        self.assertIsNone(columns["all_missing"]["numeric_statistics"])
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_duplicate_rows_with_unhashable_values_are_counted(self):
        frame = pd.DataFrame(
            {"payload": [[1], [1], [2], [3]]},
            dtype=object,
        )
        snapshot = make_snapshot({"events": frame})

        profile = profile_snapshot(snapshot)
        table = profile["tables"]["events"]

        self.assertEqual(table["row_count"], 4)
        self.assertEqual(table["duplicate_row_count"], 1)
        self.assertEqual(table["unique_row_count"], 3)
        self.assertEqual(table["columns"][0]["unique_value_count"], 3)
        self.assertIsNone(table["columns"][0]["numeric_statistics"])
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_unhashable_dict_values_ignore_key_order(self):
        first = {
            "outer": {"a": 1, "b": 2},
            "items": [{"x": 1, "y": 2}],
        }
        second = {
            "items": [{"y": 2, "x": 1}],
            "outer": {"b": 2, "a": 1},
        }
        third = {
            "outer": {"a": 1, "b": 3},
            "items": [{"x": 1, "y": 2}],
        }
        frame = pd.DataFrame(
            {
                "payload": pd.Series(
                    [first, second, third], dtype=object
                ),
                "tags": pd.Series(
                    [{"a", "b"}, {"b", "a"}, {"a", "c"}],
                    dtype=object,
                ),
            }
        )
        snapshot = make_snapshot({"events": frame})

        profile = profile_snapshot(snapshot)
        table = profile["tables"]["events"]

        self.assertEqual(table["duplicate_row_count"], 1)
        self.assertEqual(table["unique_row_count"], 2)
        self.assertEqual(table["columns"][0]["unique_value_count"], 2)
        self.assertEqual(table["columns"][1]["unique_value_count"], 2)
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_numeric_statistics_for_numeric_dtypes_and_numeric_strings(self):
        frame = pd.DataFrame(
            {
                "integers": pd.Series([1, 2, 3, 4], dtype="int64"),
                "amount_text": pd.Series(
                    ["10.5", "20", "", None], dtype=object
                ),
                "mixed_text": pd.Series(["1", "two", "3", "4"], dtype="str"),
                "flag": pd.Series([True, False, True, False], dtype="bool"),
                "non_finite": pd.Series(
                    [1.0, float("inf"), 2.0, 3.0], dtype="float64"
                ),
                "empty_only": pd.Series(["", "", "", ""], dtype="str"),
            }
        )
        snapshot = make_snapshot({"numbers": frame})
        frame_before = frame.copy(deep=True)

        profile = profile_snapshot(snapshot)
        columns = {
            column["name"]: column
            for column in profile["tables"]["numbers"]["columns"]
        }

        integers = columns["integers"]["numeric_statistics"]
        self.assertEqual(integers["count"], 4)
        self.assertEqual(integers["min"], 1.0)
        self.assertEqual(integers["max"], 4.0)
        self.assertEqual(integers["mean"], 2.5)
        self.assertEqual(integers["median"], 2.5)
        self.assertAlmostEqual(integers["std_dev"], math.sqrt(1.25))

        amount = columns["amount_text"]["numeric_statistics"]
        self.assertEqual(amount["count"], 2)
        self.assertEqual(amount["min"], 10.5)
        self.assertEqual(amount["max"], 20.0)
        self.assertEqual(amount["mean"], 15.25)
        self.assertEqual(amount["median"], 15.25)
        self.assertEqual(amount["std_dev"], 4.75)

        self.assertIsNone(columns["mixed_text"]["numeric_statistics"])
        self.assertIsNone(columns["flag"]["numeric_statistics"])
        self.assertIsNone(columns["non_finite"]["numeric_statistics"])
        self.assertIsNone(columns["empty_only"]["numeric_statistics"])
        self.assertEqual(columns["non_finite"]["unique_value_count"], 4)
        self.assertEqual(columns["empty_only"]["empty_count"], 4)
        self.assertEqual(columns["empty_only"]["missing_count"], 0)
        self.assertEqual(columns["empty_only"]["unique_value_count"], 1)

        pd.testing.assert_frame_equal(snapshot.tables["numbers"], frame_before)
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_large_integers_do_not_crash_numeric_profiling(self):
        huge = 10**400
        frame = pd.DataFrame(
            {
                "huge": pd.Series([huge, huge + 1], dtype=object),
                "huge_text": pd.Series(["9" * 5000, "1"], dtype="str"),
                "normal": pd.Series([1, 2], dtype="int64"),
            }
        )
        snapshot = make_snapshot({"numbers": frame})
        frame_before = frame.copy(deep=True)

        profile = profile_snapshot(snapshot)
        columns = {
            column["name"]: column
            for column in profile["tables"]["numbers"]["columns"]
        }

        self.assertIsNone(columns["huge"]["numeric_statistics"])
        self.assertEqual(columns["huge"]["unique_value_count"], 2)
        self.assertIsNone(columns["huge_text"]["numeric_statistics"])
        self.assertEqual(columns["normal"]["numeric_statistics"]["count"], 2)
        pd.testing.assert_frame_equal(snapshot.tables["numbers"], frame_before)
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_leading_zero_identifiers_do_not_get_numeric_statistics(self):
        frame = pd.DataFrame(
            {
                "leading_zero_ids": pd.Series(
                    ["007", "010", "007"], dtype="str"
                ),
                "signed_leading": pd.Series(
                    ["-007", "+010", "0007"], dtype="str"
                ),
                "leading_decimal": pd.Series(
                    ["00.5", "01.0", "00.0"], dtype="str"
                ),
                "zero_ok": pd.Series(["0", "0", "0"], dtype="str"),
                "decimal_ok": pd.Series(["0.5", "0", "0.5"], dtype="str"),
                "signed_decimal_ok": pd.Series(
                    ["-0.5", "0.25", ".5"], dtype="str"
                ),
            }
        )
        snapshot = make_snapshot({"identifiers": frame})
        frame_before = frame.copy(deep=True)

        profile = profile_snapshot(snapshot)
        columns = {
            column["name"]: column
            for column in profile["tables"]["identifiers"]["columns"]
        }

        self.assertIsNone(
            columns["leading_zero_ids"]["numeric_statistics"]
        )
        self.assertEqual(
            columns["leading_zero_ids"]["unique_value_count"], 2
        )
        self.assertEqual(
            columns["leading_zero_ids"]["missing_count"], 0
        )
        self.assertEqual(columns["leading_zero_ids"]["empty_count"], 0)
        self.assertIsNone(columns["signed_leading"]["numeric_statistics"])
        self.assertIsNone(columns["leading_decimal"]["numeric_statistics"])

        zero = columns["zero_ok"]["numeric_statistics"]
        self.assertEqual(zero["count"], 3)
        self.assertEqual(zero["min"], 0.0)
        self.assertEqual(zero["max"], 0.0)
        self.assertEqual(zero["mean"], 0.0)

        decimal = columns["decimal_ok"]["numeric_statistics"]
        self.assertEqual(decimal["count"], 3)
        self.assertEqual(decimal["min"], 0.0)
        self.assertEqual(decimal["max"], 0.5)
        self.assertAlmostEqual(decimal["mean"], 1.0 / 3.0)
        self.assertEqual(decimal["median"], 0.5)

        signed_decimal = columns["signed_decimal_ok"]["numeric_statistics"]
        self.assertEqual(signed_decimal["count"], 3)
        self.assertEqual(signed_decimal["min"], -0.5)
        self.assertEqual(signed_decimal["max"], 0.5)

        pd.testing.assert_frame_equal(
            snapshot.tables["identifiers"], frame_before
        )
        self.assertEqual(
            snapshot.tables["identifiers"]["leading_zero_ids"].tolist(),
            ["007", "010", "007"],
        )
        for value in snapshot.tables["identifiers"][
            "leading_zero_ids"
        ].tolist():
            self.assertIs(type(value), str)
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_integer_precision_boundary_around_two_to_the_53(self):
        max_safe = (2**53) - 1
        first_unsafe = max_safe + 1
        second_unsafe = max_safe + 2
        frame = pd.DataFrame(
            {
                "safe_int": pd.Series(
                    [max_safe, -max_safe], dtype=object
                ),
                "unsafe_int": pd.Series(
                    [first_unsafe, -first_unsafe], dtype=object
                ),
                "unsafe_adjacent": pd.Series(
                    [second_unsafe, first_unsafe], dtype=object
                ),
                "safe_text": pd.Series(
                    [str(max_safe), str(-max_safe)], dtype="str"
                ),
                "unsafe_text": pd.Series(
                    [str(first_unsafe), str(second_unsafe)], dtype="str"
                ),
                "unsafe_negative_text": pd.Series(
                    [str(-first_unsafe), str(-second_unsafe)], dtype="str"
                ),
                "unsafe_decimal_text": pd.Series(
                    [f"{first_unsafe}.0", f"{second_unsafe}.0"], dtype="str"
                ),
                "unsafe_float": pd.Series(
                    [float(first_unsafe), float(second_unsafe)],
                    dtype="float64",
                ),
                "very_long_text": pd.Series(
                    ["9" * 100, "1" + "0" * 100], dtype="str"
                ),
            }
        )
        snapshot = make_snapshot({"integers": frame})
        frame_before = frame.copy(deep=True)

        profile = profile_snapshot(snapshot)
        columns = {
            column["name"]: column
            for column in profile["tables"]["integers"]["columns"]
        }

        safe_int = columns["safe_int"]["numeric_statistics"]
        self.assertEqual(safe_int["count"], 2)
        self.assertEqual(safe_int["min"], float(-max_safe))
        self.assertEqual(safe_int["max"], float(max_safe))
        self.assertEqual(safe_int["mean"], 0.0)
        self.assertEqual(safe_int["median"], 0.0)

        safe_text = columns["safe_text"]["numeric_statistics"]
        self.assertEqual(safe_text["count"], 2)
        self.assertEqual(safe_text["min"], float(-max_safe))
        self.assertEqual(safe_text["max"], float(max_safe))

        self.assertIsNone(columns["unsafe_int"]["numeric_statistics"])
        self.assertIsNone(
            columns["unsafe_adjacent"]["numeric_statistics"]
        )
        self.assertIsNone(columns["unsafe_text"]["numeric_statistics"])
        self.assertIsNone(
            columns["unsafe_negative_text"]["numeric_statistics"]
        )
        self.assertIsNone(
            columns["unsafe_decimal_text"]["numeric_statistics"]
        )
        self.assertIsNone(columns["unsafe_float"]["numeric_statistics"])
        self.assertIsNone(
            columns["very_long_text"]["numeric_statistics"]
        )

        pd.testing.assert_frame_equal(
            snapshot.tables["integers"], frame_before
        )
        raw_safe = snapshot.tables["integers"]["safe_int"].tolist()
        self.assertEqual(raw_safe, [max_safe, -max_safe])
        self.assertIs(type(raw_safe[0]), int)
        self.assertEqual(
            snapshot.tables["integers"]["unsafe_text"].tolist(),
            [str(first_unsafe), str(second_unsafe)],
        )
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_string_sentinels_and_whitespace_are_not_missing(self):
        frame = pd.DataFrame(
            {
                "empty_text": pd.Series(["", "", ""], dtype="str"),
                "na_text": pd.Series(["NA", "NA", "NA"], dtype="str"),
                "null_text": pd.Series(["null", "null", "null"], dtype="str"),
                "space_only": pd.Series([" ", "  ", " "], dtype="str"),
            }
        )
        snapshot = make_snapshot({"text_values": frame})
        frame_before = frame.copy(deep=True)

        profile = profile_snapshot(snapshot)
        columns = {
            column["name"]: column
            for column in profile["tables"]["text_values"]["columns"]
        }

        self.assertEqual(columns["empty_text"]["missing_count"], 0)
        self.assertEqual(columns["empty_text"]["empty_count"], 3)
        self.assertEqual(columns["empty_text"]["unique_value_count"], 1)

        for name in ("na_text", "null_text"):
            with self.subTest(column=name):
                self.assertEqual(columns[name]["missing_count"], 0)
                self.assertEqual(columns[name]["empty_count"], 0)
                self.assertEqual(columns[name]["unique_value_count"], 1)
                self.assertIsNone(columns[name]["numeric_statistics"])

        self.assertEqual(columns["space_only"]["missing_count"], 0)
        self.assertEqual(columns["space_only"]["empty_count"], 0)
        self.assertEqual(columns["space_only"]["unique_value_count"], 2)
        self.assertIsNone(columns["space_only"]["numeric_statistics"])

        pd.testing.assert_frame_equal(
            snapshot.tables["text_values"], frame_before
        )
        self.assertEqual(
            snapshot.tables["text_values"]["space_only"].tolist(),
            [" ", "  ", " "],
        )
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_json_safe_metadata_and_numpy_values(self):
        frame = pd.DataFrame(
            {"score": np.array([1, 2, 3], dtype=np.int64)}
        )
        source_metadata = {
            "source_name": "numpy.csv",
            "rows": np.int64(3),
            "ratio": np.float64("nan"),
            "limit": np.float64("inf"),
            "nested": {
                "flag": np.bool_(True),
                "values": (np.int64(1), 2.5),
            },
        }
        sampling_metadata = {
            "metrics": {
                "sampled": np.bool_(False),
                "source_rows": np.int64(3),
                "loaded_rows": 3,
            }
        }
        snapshot = make_snapshot(
            {"metrics": frame},
            source_metadata=source_metadata,
            sampling_metadata=sampling_metadata,
        )
        metadata_before = copy.deepcopy(source_metadata)

        profile = profile_snapshot(snapshot)

        safe_source = profile["source_metadata"]
        self.assertEqual(safe_source["rows"], 3)
        self.assertIs(type(safe_source["rows"]), int)
        self.assertIsNone(safe_source["ratio"])
        self.assertIsNone(safe_source["limit"])
        self.assertIs(safe_source["nested"]["flag"], True)
        self.assertEqual(safe_source["nested"]["values"], [1, 2.5])
        table = profile["tables"]["metrics"]
        self.assertEqual(table["statistics_scope"], "full_source")
        self.assertEqual(table["source_row_count"], 3)
        self.assertIs(table["sampling_metadata"]["sampled"], False)
        self.assertEqual(table["source_row_count"], 3)
        stats = table["columns"][0]["numeric_statistics"]
        self.assertEqual(stats["count"], 3)
        self.assertIs(type(stats["mean"]), float)

        self.assertEqual(snapshot.source_metadata, metadata_before)
        self.assert_json_safe(profile)
        json.dumps(profile, allow_nan=False)

    def test_missing_sampling_metadata_reports_unknown_scope(self):
        frame = pd.DataFrame({"label": ["fraud", "legit"]})
        snapshot = make_snapshot(
            {"events": frame},
            sampling_metadata={"events": {}},
        )

        table = profile_snapshot(snapshot)["tables"]["events"]

        self.assertEqual(table["statistics_scope"], "unknown")
        self.assertIsNone(table["source_row_count"])
        self.assertEqual(table["sampling_metadata"], {})
        self.assertEqual(table["row_count"], 2)

    def test_target_suggestions_are_heuristic_only(self):
        frame = pd.DataFrame(
            {
                "transaction_label": ["fraud", "legit"],
                "target": ["1", "0"],
                "CLASS": ["a", "b"],
                "is_fraud": ["yes", "no"],
                "normal_feature": ["1", "2"],
                "": ["1", "2"],
            }
        )
        snapshot = make_snapshot({"events": frame})

        profile = profile_snapshot(snapshot)
        suggestions = profile["tables"]["events"][
            "target_column_suggestions"
        ]

        self.assertEqual(
            [item["column"] for item in suggestions],
            ["transaction_label", "target", "CLASS", "is_fraud"],
        )
        for suggestion in suggestions:
            self.assertIs(suggestion["confirmed"], False)
            self.assertTrue(suggestion["reasons"])
        note = profile["target_column_suggestion_note"].lower()
        self.assertIn("heuristic", note)
        self.assertIn("not confirmed labels", note)

    def test_invalid_snapshot_rejected(self):
        for invalid in (None, {}, pd.DataFrame({"a": ["1"]})):
            with self.subTest(invalid=type(invalid).__name__):
                with self.assertRaisesRegex(
                    TypeError, "DatasetSnapshot"
                ):
                    profile_snapshot(invalid)

    def test_profiling_does_not_open_files(self):
        snapshot = make_snapshot(
            {"events": pd.DataFrame({"amount": ["10", "20"]})}
        )
        with mock.patch(
            "builtins.open", side_effect=AssertionError("open called")
        ):
            with mock.patch.object(
                Path, "open", side_effect=AssertionError("Path.open called")
            ):
                with mock.patch(
                    "io.open", side_effect=AssertionError("io.open called")
                ):
                    profile = profile_snapshot(snapshot)

        self.assertEqual(profile["tables"]["events"]["row_count"], 2)


if __name__ == "__main__":
    unittest.main()
