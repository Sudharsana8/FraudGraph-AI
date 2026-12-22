import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.bundle import ModelBundle
from src.models.predictor import predict_with_bundle


class TableEstimator:
    def __init__(self, classes, probabilities, feature_names):
        self.classes_ = np.array(classes, dtype=object)
        self._probabilities = np.asarray(probabilities, dtype=float)
        self.n_features_in_ = len(feature_names)
        self.feature_names_in_ = np.array(feature_names, dtype=object)
        self.seen_columns = None

    def predict_proba(self, frame):
        if len(frame) != len(self._probabilities):
            raise AssertionError("Unexpected number of rows.")
        self.seen_columns = list(frame.columns)
        return self._probabilities


def make_bundle(**overrides):
    data = {
        "dataset_id": "sample",
        "version": "v1",
        "display_name": "Sample",
        "task_type": "binary_classification",
        "target_name": "label",
        "positive_class": "fraud",
        "class_labels": {"legit": "Legitimate", "fraud": "Fraud"},
        "score_column": "Fraud_Probability",
        "default_threshold": 0.7,
        "model_path": "models/fraud_detection_rf.pkl",
        "input_mode": "model_ready",
        "id_column": "account_id",
        "optional_columns": ["account_id", "note"],
        "feature_source": "metadata",
        "feature_names": ["amount", "count"],
        "n_features": 2,
    }
    data.update(overrides)
    return ModelBundle.from_dict(data, project_root=PROJECT_ROOT)


class TestGenericPrediction(unittest.TestCase):
    def make_frame(self):
        return pd.DataFrame(
            {
                "count": [1, 2, 3],
                "account_id": ["a", "b", "c"],
                "note": ["first", "second", "third"],
                "amount": [10.0, 20.0, 30.0],
            },
            index=["r1", "r2", "r3"],
        )

    def make_estimator(self):
        return TableEstimator(
            classes=["legit", "fraud"],
            probabilities=[[0.8, 0.2], [0.1, 0.9], [0.3, 0.7]],
            feature_names=["amount", "count"],
        )

    def test_string_labels_and_configured_score_column(self):
        frame = self.make_frame()
        estimator = self.make_estimator()
        bundle = make_bundle()

        result = predict_with_bundle(frame, bundle, model=estimator)

        self.assertEqual(
            list(result.columns),
            ["Prediction", "Label", "Fraud_Probability"],
        )
        self.assertEqual(result.index.tolist(), ["r1", "r2", "r3"])
        self.assertEqual(result["Prediction"].tolist(), ["legit", "fraud", "fraud"])
        self.assertEqual(result["Label"].tolist(), ["Legitimate", "Fraud", "Fraud"])
        np.testing.assert_allclose(
            result["Fraud_Probability"].to_numpy(), [0.2, 0.9, 0.7]
        )
        self.assertEqual(estimator.seen_columns, ["amount", "count"])

    def test_custom_threshold_overrides_default(self):
        frame = self.make_frame()
        estimator = self.make_estimator()
        bundle = make_bundle()

        result = predict_with_bundle(
            frame, bundle, model=estimator, threshold=0.95
        )

        self.assertEqual(result["Prediction"].tolist(), ["legit", "legit", "legit"])
        self.assertEqual(result["Label"].tolist(), ["Legitimate"] * 3)
        np.testing.assert_allclose(
            result["Fraud_Probability"].to_numpy(), [0.2, 0.9, 0.7]
        )

    def test_integer_classes_and_nonstandard_positive_class(self):
        frame = pd.DataFrame(
            {"amount": [1.0, 2.0], "count": [3.0, 4.0]}, index=["x1", "x2"]
        )
        estimator = TableEstimator(
            classes=[0, 1],
            probabilities=[[0.9, 0.1], [0.2, 0.8]],
            feature_names=["amount", "count"],
        )
        bundle = make_bundle(
            positive_class=0,
            class_labels={"0": "Cleared", "1": "Flagged"},
            score_column="Cleared_Probability",
            optional_columns=[],
        )

        result = predict_with_bundle(frame, bundle, model=estimator)

        self.assertEqual(
            list(result.columns),
            ["Prediction", "Label", "Cleared_Probability"],
        )
        self.assertEqual(result["Prediction"].tolist(), [0, 1])
        self.assertEqual(result["Label"].tolist(), ["Cleared", "Flagged"])
        np.testing.assert_allclose(
            result["Cleared_Probability"].to_numpy(), [0.9, 0.2]
        )

    def test_optional_columns_are_configurable(self):
        frame = self.make_frame()
        estimator = self.make_estimator()
        bundle = make_bundle()

        frame_with_unlisted_column = frame.copy()
        frame_with_unlisted_column["txId"] = [1, 2, 3]
        with self.assertRaises(ValueError) as ctx:
            predict_with_bundle(frame_with_unlisted_column, bundle, model=estimator)
        self.assertIn("txId", str(ctx.exception))

    def test_missing_feature_is_rejected(self):
        frame = self.make_frame().drop(columns=["amount"])
        estimator = self.make_estimator()
        bundle = make_bundle()

        with self.assertRaises(ValueError) as ctx:
            predict_with_bundle(frame, bundle, model=estimator)
        self.assertIn("amount", str(ctx.exception))

    def test_threshold_validation(self):
        frame = self.make_frame()
        estimator = self.make_estimator()
        bundle = make_bundle()

        with self.assertRaises(ValueError):
            predict_with_bundle(frame, bundle, model=estimator, threshold=1.1)
        with self.assertRaises(TypeError):
            predict_with_bundle(frame, bundle, model=estimator, threshold="0.5")

    def test_rejects_non_bundle_object(self):
        with self.assertRaises(TypeError):
            predict_with_bundle(self.make_frame(), object())


if __name__ == "__main__":
    unittest.main()
