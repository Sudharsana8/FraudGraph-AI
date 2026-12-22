import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_THRESHOLD, MODEL_PATH
from src.features.schema import get_feature_names
from src.models.predictor import load_model, predict_transactions
from tests.elliptic_support import elliptic_model_skip_reason


class TestPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reason = elliptic_model_skip_reason()
        if reason:
            raise unittest.SkipTest(reason)
        cls.model = load_model(MODEL_PATH)
        cls.features = get_feature_names(cls.model)

    def make_frame(self, n_rows=25):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(n_rows, len(self.features)))
        values[0, :] = 0.0
        return pd.DataFrame(values, columns=self.features)

    def direct_illicit_probability(self, frame):
        probabilities = self.model.predict_proba(frame[self.features])
        illicit_index = list(self.model.classes_).index(1)
        return probabilities[:, illicit_index]

    def test_model_artifact_contract(self):
        self.assertEqual(self.model.n_features_in_, 166)
        self.assertEqual(len(self.features), 166)
        self.assertEqual(self.features[0], "time_step")
        self.assertEqual(self.features[-1], "feature_165")
        self.assertEqual(list(self.model.classes_), [1, 2])
        self.assertEqual(self.model.n_estimators, 200)
        self.assertEqual(self.model.class_weight, "balanced")
        self.assertTrue(MODEL_PATH.is_file())

    def test_default_threshold_is_090(self):
        self.assertEqual(DEFAULT_THRESHOLD, 0.90)

        frame = self.make_frame()
        default_result = predict_transactions(frame, model=self.model)
        explicit_result = predict_transactions(frame, model=self.model, threshold=0.90)

        pd.testing.assert_frame_equal(default_result, explicit_result)

    def test_output_structure_and_index_preserved(self):
        frame = self.make_frame()
        frame.index = [f"row-{i}" for i in range(len(frame))]

        result = predict_transactions(frame, model=self.model)

        self.assertEqual(
            list(result.columns),
            ["Prediction", "Label", "Illicit_Probability"],
        )
        self.assertEqual(list(result.index), list(frame.index))
        self.assertEqual(len(result), len(frame))
        self.assertTrue(set(result["Prediction"]).issubset({1, 2}))
        self.assertTrue(result["Illicit_Probability"].between(0.0, 1.0).all())

    def test_illicit_probability_uses_class_label_1(self):
        frame = self.make_frame()

        result = predict_transactions(frame, model=self.model)
        expected = self.direct_illicit_probability(frame)

        np.testing.assert_allclose(result["Illicit_Probability"].to_numpy(), expected)

    def test_predictions_follow_threshold_rule(self):
        frame = self.make_frame()
        probability = self.direct_illicit_probability(frame)

        for threshold in (0.5, 0.75, 0.90, 0.95):
            with self.subTest(threshold=threshold):
                result = predict_transactions(frame, model=self.model, threshold=threshold)
                expected = np.where(probability >= threshold, 1, 2)
                np.testing.assert_array_equal(result["Prediction"].to_numpy(), expected)

                expected_labels = [
                    "Illicit" if prediction == 1 else "Licit"
                    for prediction in expected
                ]
                self.assertEqual(result["Label"].tolist(), expected_labels)

    def test_threshold_boundaries(self):
        frame = self.make_frame()
        probability = self.direct_illicit_probability(frame)

        result_zero = predict_transactions(frame, model=self.model, threshold=0.0)
        self.assertTrue((result_zero["Prediction"] == 1).all())

        result_one = predict_transactions(frame, model=self.model, threshold=1.0)
        expected_one = np.where(probability >= 1.0, 1, 2)
        np.testing.assert_array_equal(result_one["Prediction"].to_numpy(), expected_one)

    def test_optional_columns_excluded_from_prediction(self):
        frame = self.make_frame()
        baseline = predict_transactions(frame, model=self.model)

        with_optional = frame.copy()
        with_optional.insert(0, "txId", range(5000, 5000 + len(frame)))
        with_optional["class"] = ["1", "2", "unknown"] * (len(frame) // 3) + ["1"] * (len(frame) % 3)

        result = predict_transactions(with_optional, model=self.model)

        pd.testing.assert_frame_equal(result, baseline)

    def test_column_order_does_not_change_output(self):
        frame = self.make_frame()
        baseline = predict_transactions(frame, model=self.model)

        reordered = frame[self.features[::-1]].copy()
        reordered["txId"] = range(len(frame))
        reordered["class"] = ["2"] * len(frame)

        result = predict_transactions(reordered, model=self.model)

        pd.testing.assert_frame_equal(result, baseline)

    def test_single_row_prediction(self):
        frame = self.make_frame().iloc[[0]]

        result = predict_transactions(frame, model=self.model)

        self.assertEqual(len(result), 1)
        self.assertIn(result["Prediction"].iloc[0], (1, 2))

    def test_default_model_loading_path(self):
        frame = self.make_frame(5)

        auto_result = predict_transactions(frame)
        loaded_result = predict_transactions(frame, model=self.model)

        pd.testing.assert_frame_equal(auto_result, loaded_result)

    def test_missing_columns_rejected(self):
        frame = self.make_frame().drop(columns=["feature_47"])

        with self.assertRaises(ValueError) as ctx:
            predict_transactions(frame, model=self.model)

        self.assertIn("feature_47", str(ctx.exception))

    def test_extra_columns_rejected(self):
        frame = self.make_frame()
        frame["in_degree"] = 1

        with self.assertRaises(ValueError) as ctx:
            predict_transactions(frame, model=self.model)

        self.assertIn("in_degree", str(ctx.exception))

    def test_invalid_feature_values_rejected(self):
        cases = {
            "nan": np.nan,
            "inf": np.inf,
            "negative_inf": -np.inf,
        }
        for name, value in cases.items():
            with self.subTest(case=name):
                frame = self.make_frame()
                frame.iloc[2, frame.columns.get_loc("feature_90")] = value

                with self.assertRaises(ValueError):
                    predict_transactions(frame, model=self.model)

        frame = self.make_frame()
        frame["feature_90"] = pd.Series(
            ["bad"] + [0.0] * (len(frame) - 1),
            index=frame.index,
            dtype=object,
        )
        with self.assertRaises(ValueError):
            predict_transactions(frame, model=self.model)

    def test_invalid_thresholds_rejected(self):
        frame = self.make_frame(3)

        for value in (-0.01, 1.01, np.nan, np.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    predict_transactions(frame, model=self.model, threshold=value)

        for value in ("0.90", None, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    predict_transactions(frame, model=self.model, threshold=value)


if __name__ == "__main__":
    unittest.main()
