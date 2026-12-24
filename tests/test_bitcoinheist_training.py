import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype, is_string_dtype

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.bitcoinheist import FEATURE_COLUMNS, TARGET_COLUMN
from src.datasets.registry import load_registry
from src.models.predictor import predict_with_bundle
from src.models.train_bitcoinheist import (
    evaluate_predictions,
    select_threshold,
    train_model,
)

PREDICTION_COLUMNS = ["Prediction", "Label", "Ransomware_Probability"]


def make_training_frame(seed=0, n_rows=400):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n_rows, len(FEATURE_COLUMNS)))
    logits = 2.0 * features[:, 0] - 1.5 * features[:, 1]
    labels = (rng.random(n_rows) < 1.0 / (1.0 + np.exp(-logits))).astype("int64")
    frame = pd.DataFrame(features, columns=list(FEATURE_COLUMNS))
    return frame, labels


class RecordingEstimator:
    def __init__(self, estimator):
        self._estimator = estimator
        self.classes_ = estimator.classes_
        self.n_features_in_ = estimator.n_features_in_
        self.feature_names_in_ = estimator.feature_names_in_
        self.seen_columns = None

    def predict_proba(self, frame):
        self.seen_columns = list(frame.columns)
        return self._estimator.predict_proba(frame)


class TestBitcoinHeistTrainingHelpers(unittest.TestCase):
    def test_select_threshold_uses_best_f1(self):
        y = np.array([0, 0, 0, 1, 1])
        probabilities = np.array([0.1, 0.2, 0.4, 0.6, 0.9])
        self.assertAlmostEqual(select_threshold(y, probabilities), 0.6)

    def test_select_threshold_is_deterministic(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        probabilities = np.array([0.05, 0.8, 0.3, 0.7, 0.9, 0.2])
        first = select_threshold(y, probabilities)
        second = select_threshold(y, probabilities)
        self.assertEqual(first, second)

    def test_select_threshold_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            select_threshold(np.array([0, 1]), np.array([0.5]))
        with self.assertRaises(ValueError):
            select_threshold(np.array([0, 0]), np.array([0.1, 0.2]))
        with self.assertRaises(ValueError):
            select_threshold(np.array([0, 1]), np.array([0.1, np.nan]))
        with self.assertRaises(ValueError):
            select_threshold(np.array([], dtype="int64"), np.array([]))

    def test_evaluate_predictions_known_values(self):
        y = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.9, 0.8, 0.2])
        result = evaluate_predictions(y, probabilities, 0.5)
        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["positive_rows"], 2)
        self.assertEqual(
            result["confusion_matrix"],
            {"tn": 1, "fp": 1, "fn": 1, "tp": 1},
        )
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1"], 0.5)
        self.assertGreater(result["pr_auc"], 0.5)
        self.assertLessEqual(result["pr_auc"], 1.0)

    def test_evaluate_predictions_rejects_bad_threshold(self):
        y = np.array([0, 1])
        probabilities = np.array([0.1, 0.9])
        with self.assertRaises(ValueError):
            evaluate_predictions(y, probabilities, 1.5)
        with self.assertRaises(ValueError):
            evaluate_predictions(y, probabilities, -0.1)

    def test_train_model_is_reproducible_and_meets_contract(self):
        x, y = make_training_frame(seed=7)
        first = train_model(x, y, random_state=42)
        second = train_model(x, y, random_state=42)
        probabilities_first = first.predict_proba(x)[:, 1]
        probabilities_second = second.predict_proba(x)[:, 1]
        self.assertTrue(
            np.allclose(probabilities_first, probabilities_second, rtol=0.0, atol=1e-12)
        )
        self.assertEqual(list(first.classes_), [0, 1])
        self.assertEqual(first.n_features_in_, len(FEATURE_COLUMNS))
        self.assertEqual(tuple(first.feature_names_in_), FEATURE_COLUMNS)

    def test_train_model_rejects_bad_input(self):
        x, y = make_training_frame(seed=1, n_rows=50)
        with self.assertRaises(TypeError):
            train_model(x.to_numpy(), y)
        with self.assertRaises(ValueError):
            train_model(x.drop(columns=["weight"]), y)
        with self.assertRaises(ValueError):
            train_model(x, y[:-1])


class TestBitcoinHeistArtifactAndRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = pd.read_csv(
            PROJECT_ROOT / "tests" / "fixtures" / "bitcoinheist_regression.csv"
        )
        cls.expected = pd.read_csv(
            PROJECT_ROOT
            / "tests"
            / "fixtures"
            / "bitcoinheist_regression_expected.csv"
        )
        cls.bundle = load_registry().get_bundle("bitcoinheist")
        cls.model = cls.bundle.load_estimator()

    def assert_matches_expected(self, result, expected=None):
        expected = self.expected if expected is None else expected
        self.assertEqual(list(result.columns), PREDICTION_COLUMNS)
        self.assertTrue(result.index.equals(expected.index))
        self.assertEqual(
            result["Prediction"].tolist(), expected["Prediction"].tolist()
        )
        self.assertEqual(result["Label"].tolist(), expected["Label"].tolist())
        np.testing.assert_allclose(
            result["Ransomware_Probability"].to_numpy(),
            expected["Ransomware_Probability"].to_numpy(),
            rtol=0.0,
            atol=1e-12,
        )

    def test_trained_artifact_loads_through_registry(self):
        registry = load_registry()
        bundle = registry.get_bundle("bitcoinheist")
        estimator = bundle.load_estimator()
        self.assertEqual(list(estimator.classes_), [0, 1])
        self.assertEqual(estimator.n_features_in_, len(FEATURE_COLUMNS))
        self.assertEqual(tuple(estimator.feature_names_in_), FEATURE_COLUMNS)

    def test_metadata_threshold_matches_recorded_metrics(self):
        metrics = json.loads(
            (PROJECT_ROOT / "models" / "bitcoinheist" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        bundle = load_registry().get_bundle("bitcoinheist")
        self.assertEqual(bundle.default_threshold, metrics["threshold"])
        self.assertEqual(metrics["threshold_selected_on"], "validation")
        self.assertIn("validation_pr_auc", bundle.metrics)
        self.assertIn("test_pr_auc", bundle.metrics)
        self.assertEqual(
            metrics["validation"]["threshold"], metrics["threshold"]
        )
        self.assertEqual(metrics["test"]["threshold"], metrics["threshold"])

    def test_regression_fixture_matches_expected(self):
        result = predict_with_bundle(self.fixture, self.bundle)

        self.assert_matches_expected(result)
        self.assertTrue(is_integer_dtype(result["Prediction"].dtype))
        self.assertTrue(is_string_dtype(result["Label"].dtype))
        self.assertTrue(
            all(isinstance(value, str) for value in result["Label"].tolist())
        )
        self.assertEqual(
            result["Ransomware_Probability"].dtype, np.dtype("float64")
        )
        self.assertEqual(set(result["Prediction"].tolist()), {0, 1})

    def test_non_default_index_is_preserved(self):
        frame = self.fixture.copy()
        custom_index = pd.Index(
            [f"fixture-{position}" for position in frame.index]
        )
        frame.index = custom_index
        expected = self.expected.copy()
        expected.index = custom_index

        result = predict_with_bundle(frame, self.bundle, model=self.model)

        self.assert_matches_expected(result, expected)

    def test_reversed_and_shuffled_rows_follow_input_order(self):
        orders = {
            "reversed": list(reversed(range(len(self.fixture)))),
            "shuffled": [7, 0, 11, 3, 5, 1, 9, 2, 10, 4, 8, 6],
        }
        for name, order in orders.items():
            with self.subTest(order=name):
                frame = self.fixture.iloc[order].copy()
                custom_index = pd.Index(
                    [f"fixture-row-{position}" for position in order]
                )
                frame.index = custom_index
                expected = self.expected.iloc[order].copy()
                expected.index = custom_index

                result = predict_with_bundle(
                    frame, self.bundle, model=self.model
                )

                self.assert_matches_expected(result, expected)

    def test_reversed_feature_columns_reach_model_in_expected_order(self):
        feature_order = list(reversed(FEATURE_COLUMNS))
        optional_columns = [
            column
            for column in self.fixture.columns
            if column not in FEATURE_COLUMNS
        ]
        reordered = self.fixture.loc[
            :, feature_order + optional_columns
        ].copy()
        self.assertEqual(
            [
                column
                for column in reordered.columns
                if column in FEATURE_COLUMNS
            ],
            feature_order,
        )
        recording_model = RecordingEstimator(self.model)

        result = predict_with_bundle(
            reordered, self.bundle, model=recording_model
        )

        self.assertEqual(recording_model.seen_columns, list(FEATURE_COLUMNS))
        self.assert_matches_expected(result)

    def test_explicit_default_threshold_matches_implicit(self):
        implicit = predict_with_bundle(
            self.fixture, self.bundle, model=self.model
        )
        explicit = predict_with_bundle(
            self.fixture,
            self.bundle,
            model=self.model,
            threshold=self.bundle.default_threshold,
        )

        pd.testing.assert_frame_equal(implicit, explicit)

    def test_custom_threshold_produces_expected_predictions(self):
        result = predict_with_bundle(
            self.fixture, self.bundle, model=self.model, threshold=0.75
        )

        self.assertEqual(list(result.columns), PREDICTION_COLUMNS)
        self.assertTrue(result.index.equals(self.fixture.index))
        np.testing.assert_allclose(
            result["Ransomware_Probability"].to_numpy(),
            self.expected["Ransomware_Probability"].to_numpy(),
            rtol=0.0,
            atol=1e-12,
        )
        expected_predictions = [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]
        expected_labels = [
            "Ransomware-associated"
            if prediction == 1
            else "Not labelled as ransomware"
            for prediction in expected_predictions
        ]
        self.assertEqual(
            result["Prediction"].tolist(), expected_predictions
        )
        self.assertEqual(result["Label"].tolist(), expected_labels)

    def test_probability_equal_to_threshold_is_classified_positive(self):
        baseline = predict_with_bundle(
            self.fixture, self.bundle, model=self.model
        )
        boundary_index = 1
        threshold = float(
            baseline.loc[boundary_index, "Ransomware_Probability"]
        )
        self.assertAlmostEqual(
            threshold,
            float(
                self.expected.loc[
                    boundary_index, "Ransomware_Probability"
                ]
            ),
            places=12,
        )

        result = predict_with_bundle(
            self.fixture,
            self.bundle,
            model=self.model,
            threshold=threshold,
        )

        self.assertEqual(
            result["Prediction"].tolist(),
            [0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        )
        self.assertEqual(
            result.loc[boundary_index, "Label"], "Ransomware-associated"
        )
        expected_predictions = np.where(
            baseline["Ransomware_Probability"].to_numpy() >= threshold,
            1,
            0,
        )
        np.testing.assert_array_equal(
            result["Prediction"].to_numpy(), expected_predictions
        )

    def test_feature_only_input_matches_full_input(self):
        full = predict_with_bundle(
            self.fixture, self.bundle, model=self.model
        )
        feature_only = self.fixture.loc[:, list(FEATURE_COLUMNS)].copy()

        result = predict_with_bundle(
            feature_only, self.bundle, model=self.model
        )

        pd.testing.assert_frame_equal(result, full)
        self.assert_matches_expected(result)
