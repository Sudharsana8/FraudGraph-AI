import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_PATH
from src.datasets.registry import load_registry
from src.models.predictor import load_model, predict_transactions, predict_with_bundle
from tests.elliptic_support import elliptic_unavailable_reasons

FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "elliptic_regression.csv"
EXPECTED_PATH = PROJECT_ROOT / "tests" / "fixtures" / "elliptic_regression_expected.csv"


class TestEllipticRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reasons = elliptic_unavailable_reasons(include_fixtures=True)
        if reasons:
            raise unittest.SkipTest("; ".join(reasons))
        cls.model = load_model(MODEL_PATH)
        cls.bundle = load_registry().get_bundle("elliptic")
        cls.fixture = pd.read_csv(FIXTURE_PATH, dtype={"txId": str, "class": str})
        cls.expected = pd.read_csv(EXPECTED_PATH, dtype={"txId": str})

    def assert_matches_expected(self, result):
        self.assertEqual(
            list(result.columns),
            ["Prediction", "Label", "Illicit_Probability"],
        )
        self.assertEqual(len(result), len(self.expected))
        self.assertEqual(result.index.tolist(), self.fixture.index.tolist())

        aligned = result.copy()
        aligned.insert(0, "txId", self.fixture["txId"].to_numpy())
        self.assertEqual(aligned["txId"].tolist(), self.expected["txId"].tolist())
        self.assertEqual(
            aligned["Prediction"].tolist(), self.expected["Prediction"].tolist()
        )
        self.assertEqual(aligned["Label"].tolist(), self.expected["Label"].tolist())
        np.testing.assert_array_equal(
            aligned["Illicit_Probability"].to_numpy(),
            self.expected["Illicit_Probability"].to_numpy(),
        )

    def test_legacy_matches_recorded_expected(self):
        result = predict_transactions(self.fixture, model=self.model)
        self.assert_matches_expected(result)

    def test_generic_bundle_matches_recorded_expected(self):
        result = predict_with_bundle(self.fixture, self.bundle, model=self.model)
        self.assert_matches_expected(result)

    def test_legacy_and_generic_are_identical(self):
        legacy = predict_transactions(self.fixture, model=self.model)
        generic = predict_with_bundle(self.fixture, self.bundle, model=self.model)
        pd.testing.assert_frame_equal(legacy, generic)

    def test_row_order_is_preserved(self):
        reversed_frame = self.fixture.iloc[::-1].reset_index(drop=True)
        result = predict_transactions(reversed_frame, model=self.model)

        self.assertEqual(result.index.tolist(), reversed_frame.index.tolist())
        aligned = result.copy()
        aligned.insert(0, "txId", reversed_frame["txId"].to_numpy())
        self.assertEqual(aligned["txId"].tolist(), list(self.expected["txId"])[::-1])
        self.assertEqual(
            aligned["Prediction"].tolist(), list(self.expected["Prediction"])[::-1]
        )
        self.assertEqual(aligned["Label"].tolist(), list(self.expected["Label"])[::-1])
        np.testing.assert_array_equal(
            aligned["Illicit_Probability"].to_numpy(),
            self.expected["Illicit_Probability"].to_numpy()[::-1],
        )


if __name__ == "__main__":
    unittest.main()
