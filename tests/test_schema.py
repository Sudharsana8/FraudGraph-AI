import sys
import types
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_PATH
from src.features.schema import get_feature_names, validate_features
from tests.elliptic_support import elliptic_model_skip_reason


class TestGetFeatureNames(unittest.TestCase):
    def test_get_feature_names_requires_feature_names_attribute(self):
        with self.assertRaises(ValueError):
            get_feature_names(object())

    def test_get_feature_names_rejects_length_mismatch(self):
        bogus = types.SimpleNamespace(
            feature_names_in_=np.array(["a", "b"], dtype=object),
            n_features_in_=3,
        )
        with self.assertRaises(ValueError):
            get_feature_names(bogus)


class TestFeatureSchema(unittest.TestCase):
    features = ["feature_a", "feature_b", "feature_c"]

    def make_frame(self, n_rows=3):
        rng = np.random.default_rng(7)
        values = rng.normal(size=(n_rows, len(self.features)))
        return pd.DataFrame(values, columns=self.features)

    def test_valid_input_exact_columns(self):
        frame = self.make_frame()
        result = validate_features(frame, self.features)

        self.assertEqual(list(result.columns), self.features)
        self.assertEqual(result.shape, frame.shape)
        self.assertTrue(all(dtype == np.float64 for dtype in result.dtypes))
        pd.testing.assert_frame_equal(result, frame)

    def test_reorders_columns_to_model_order(self):
        frame = self.make_frame()
        shuffled = frame[self.features[::-1]]

        result = validate_features(shuffled, self.features)

        self.assertEqual(list(result.columns), self.features)
        pd.testing.assert_frame_equal(result, frame)

    def test_optional_columns_allowed_and_excluded(self):
        frame = self.make_frame()
        with_extra = frame.copy()
        with_extra.insert(0, "txId", [1001, 1002, 1003])
        with_extra["class"] = ["1", "2", "unknown"]

        result = validate_features(with_extra, self.features)

        self.assertEqual(list(result.columns), self.features)
        self.assertNotIn("txId", result.columns)
        self.assertNotIn("class", result.columns)
        pd.testing.assert_frame_equal(result, frame)

    def test_missing_feature_column_rejected(self):
        frame = self.make_frame().drop(columns=["feature_b"])

        with self.assertRaises(ValueError) as ctx:
            validate_features(frame, self.features)

        self.assertIn("feature_b", str(ctx.exception))
        self.assertIn("missing", str(ctx.exception))

    def test_unknown_feature_column_rejected(self):
        frame = self.make_frame()
        frame["unknown_feature"] = 1.0

        with self.assertRaises(ValueError) as ctx:
            validate_features(frame, self.features)

        self.assertIn("unknown_feature", str(ctx.exception))
        self.assertIn("unknown", str(ctx.exception))

    def test_graph_feature_columns_rejected(self):
        frame = self.make_frame()
        frame["in_degree"] = 1
        frame["out_degree"] = 2
        frame["total_degree"] = 3

        with self.assertRaises(ValueError) as ctx:
            validate_features(frame, self.features)

        message = str(ctx.exception)
        self.assertIn("in_degree", message)
        self.assertIn("out_degree", message)
        self.assertIn("total_degree", message)

    def test_duplicate_columns_rejected(self):
        frame = self.make_frame()
        duplicated = pd.concat([frame, frame[["feature_b"]]], axis=1)

        with self.assertRaises(ValueError) as ctx:
            validate_features(duplicated, self.features)

        self.assertIn("duplicate", str(ctx.exception).lower())

    def test_non_numeric_feature_rejected(self):
        frame = self.make_frame()
        frame["feature_b"] = pd.Series(
            ["not-a-number"] + [0.0] * (len(frame) - 1),
            index=frame.index,
            dtype=object,
        )

        with self.assertRaises(ValueError) as ctx:
            validate_features(frame, self.features)

        self.assertIn("feature_b", str(ctx.exception))
        self.assertIn("Non-numeric", str(ctx.exception))

    def test_boolean_feature_rejected(self):
        frame = self.make_frame()
        frame["feature_b"] = True

        with self.assertRaises(ValueError) as ctx:
            validate_features(frame, self.features)

        self.assertIn("feature_b", str(ctx.exception))

    def test_nan_rejected(self):
        frame = self.make_frame()
        frame.iloc[1, frame.columns.get_loc("feature_b")] = np.nan

        with self.assertRaises(ValueError) as ctx:
            validate_features(frame, self.features)

        message = str(ctx.exception)
        self.assertIn("feature_b", message)
        self.assertIn("NaN", message)

    def test_infinite_values_rejected(self):
        for bad_value in (np.inf, -np.inf):
            with self.subTest(bad_value=bad_value):
                frame = self.make_frame()
                frame.iloc[0, frame.columns.get_loc("feature_a")] = bad_value

                with self.assertRaises(ValueError) as ctx:
                    validate_features(frame, self.features)

                self.assertIn("feature_a", str(ctx.exception))

    def test_empty_frame_rejected(self):
        frame = self.make_frame().iloc[0:0]

        with self.assertRaises(ValueError) as ctx:
            validate_features(frame, self.features)

        self.assertIn("no rows", str(ctx.exception))

    def test_non_dataframe_rejected(self):
        with self.assertRaises(TypeError):
            validate_features(np.ones((2, len(self.features))), self.features)

        with self.assertRaises(TypeError):
            validate_features([{"feature_a": 1}], self.features)


class TestEllipticFeatureSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reason = elliptic_model_skip_reason()
        if reason:
            raise unittest.SkipTest(reason)
        cls.model = joblib.load(MODEL_PATH)
        cls.features = get_feature_names(cls.model)

    def make_frame(self, n_rows=3):
        rng = np.random.default_rng(7)
        values = rng.normal(size=(n_rows, len(self.features)))
        return pd.DataFrame(values, columns=self.features)

    def test_feature_names_derived_from_model(self):
        self.assertEqual(len(self.features), 166)
        self.assertEqual(self.features[0], "time_step")
        self.assertEqual(
            self.features,
            ["time_step"] + [f"feature_{i}" for i in range(1, 166)],
        )
        self.assertEqual(list(self.model.feature_names_in_), self.features)

    def test_valid_input_exact_columns(self):
        frame = self.make_frame()
        result = validate_features(frame, self.features)

        self.assertEqual(list(result.columns), self.features)
        self.assertEqual(result.shape, frame.shape)
        self.assertTrue(all(dtype == np.float64 for dtype in result.dtypes))
        pd.testing.assert_frame_equal(result, frame)

    def test_reorders_columns_to_model_order(self):
        frame = self.make_frame()
        shuffled = frame[self.features[::-1]]

        result = validate_features(shuffled, self.features)

        self.assertEqual(list(result.columns), self.features)
        pd.testing.assert_frame_equal(result, frame)

    def test_optional_columns_allowed_and_excluded(self):
        frame = self.make_frame()
        with_extra = frame.copy()
        with_extra.insert(0, "txId", [1001, 1002, 1003])
        with_extra["class"] = ["1", "2", "unknown"]

        result = validate_features(with_extra, self.features)

        self.assertEqual(list(result.columns), self.features)
        self.assertNotIn("txId", result.columns)
        self.assertNotIn("class", result.columns)
        pd.testing.assert_frame_equal(result, frame)


if __name__ == "__main__":
    unittest.main()
