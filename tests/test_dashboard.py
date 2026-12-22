import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard import (
    format_threshold,
    heldout_metric_rows,
    load_dataset_assets,
    score_evidence,
)
from src.datasets.bitcoinheist import FEATURE_COLUMNS
from src.datasets.registry import load_registry
from src.models.bundle import ModelBundle
from tests.elliptic_support import (
    elliptic_assets_skip_reason,
    elliptic_bundle_skip_reason,
    elliptic_fixture_skip_reason,
)

FIXTURES = PROJECT_ROOT / "tests" / "fixtures"
ELLIPTIC_ASSETS_SKIP_REASON = elliptic_assets_skip_reason()
ELLIPTIC_BUNDLE_SKIP_REASON = elliptic_bundle_skip_reason()
ELLIPTIC_FIXTURE_SKIP_REASON = elliptic_fixture_skip_reason()


class TestDashboardModelLoading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = load_registry()
        (
            cls.bitcoin_bundle,
            cls.bitcoin_model,
            cls.bitcoin_features,
        ) = load_dataset_assets(cls.registry, "bitcoinheist")
        if ELLIPTIC_BUNDLE_SKIP_REASON:
            cls.elliptic_bundle = None
            cls.elliptic_model = None
            cls.elliptic_features = None
        else:
            (
                cls.elliptic_bundle,
                cls.elliptic_model,
                cls.elliptic_features,
            ) = load_dataset_assets(cls.registry, "elliptic")

    def test_bitcoinheist_loads_its_own_bundle_and_model(self):
        self.assertEqual(self.bitcoin_bundle.dataset_id, "bitcoinheist")
        self.assertEqual(
            self.bitcoin_bundle.model_path,
            self.registry.get_entry("bitcoinheist").model_path,
        )
        self.assertEqual(
            type(self.bitcoin_model).__name__, "HistGradientBoostingClassifier"
        )
        self.assertEqual(tuple(self.bitcoin_features), FEATURE_COLUMNS)
        self.assertEqual(
            self.bitcoin_bundle.score_column, "Ransomware_Probability"
        )

    @unittest.skipIf(
        bool(ELLIPTIC_BUNDLE_SKIP_REASON), ELLIPTIC_BUNDLE_SKIP_REASON
    )
    def test_elliptic_loads_its_own_bundle_and_model(self):
        self.assertEqual(self.elliptic_bundle.dataset_id, "elliptic")
        self.assertEqual(
            self.elliptic_bundle.model_path,
            self.registry.get_entry("elliptic").model_path,
        )
        self.assertEqual(
            type(self.elliptic_model).__name__, "RandomForestClassifier"
        )
        self.assertEqual(len(self.elliptic_features), 166)
        self.assertEqual(
            len(self.elliptic_features), self.elliptic_bundle.n_features
        )
        self.assertEqual(
            self.elliptic_bundle.score_column, "Illicit_Probability"
        )

    def test_bitcoinheist_threshold_comes_from_its_metadata(self):
        self.assertEqual(
            format_threshold(self.bitcoin_bundle.default_threshold), "0.7013"
        )
        self.assertAlmostEqual(
            self.bitcoin_bundle.default_threshold, 0.7012923701753254, places=12
        )

    @unittest.skipIf(
        bool(ELLIPTIC_BUNDLE_SKIP_REASON), ELLIPTIC_BUNDLE_SKIP_REASON
    )
    def test_elliptic_threshold_comes_from_its_metadata(self):
        self.assertEqual(
            format_threshold(self.elliptic_bundle.default_threshold), "0.90"
        )

    def test_bitcoinheist_heldout_metrics_are_dataset_specific(self):
        bitcoin_rows = dict(heldout_metric_rows(self.bitcoin_bundle))
        self.assertIn("0.0057", bitcoin_rows["Test PR-AUC"])
        self.assertIn("0.0645", bitcoin_rows["Test PR-AUC"])
        self.assertNotIn("0.5534", bitcoin_rows["Test PR-AUC"])
        self.assertIn(
            "Selected on validation by f1", bitcoin_rows["Threshold selection"]
        )

    @unittest.skipIf(
        bool(ELLIPTIC_BUNDLE_SKIP_REASON), ELLIPTIC_BUNDLE_SKIP_REASON
    )
    def test_elliptic_heldout_metrics_are_dataset_specific(self):
        elliptic_rows = dict(heldout_metric_rows(self.elliptic_bundle))
        self.assertIn("0.5534", elliptic_rows["Test PR-AUC"])
        self.assertIn("0.9306", elliptic_rows["Test PR-AUC"])
        self.assertNotIn("0.0057", elliptic_rows["Test PR-AUC"])


class TestDashboardPredictionFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = load_registry()
        (
            cls.bitcoin_bundle,
            cls.bitcoin_model,
            _,
        ) = load_dataset_assets(cls.registry, "bitcoinheist")
        cls.bitcoin_fixture = pd.read_csv(FIXTURES / "bitcoinheist_regression.csv")
        cls.bitcoin_expected = pd.read_csv(
            FIXTURES / "bitcoinheist_regression_expected.csv"
        )
        if ELLIPTIC_FIXTURE_SKIP_REASON:
            cls.elliptic_fixture = None
            cls.elliptic_expected = None
        else:
            cls.elliptic_fixture = pd.read_csv(
                FIXTURES / "elliptic_regression.csv",
                dtype={"txId": str, "class": str},
            )
            cls.elliptic_expected = pd.read_csv(
                FIXTURES / "elliptic_regression_expected.csv",
                dtype={"txId": str},
            )
        if ELLIPTIC_BUNDLE_SKIP_REASON:
            cls.elliptic_bundle = None
            cls.elliptic_model = None
        else:
            (
                cls.elliptic_bundle,
                cls.elliptic_model,
                _,
            ) = load_dataset_assets(cls.registry, "elliptic")

    @unittest.skipIf(
        bool(ELLIPTIC_ASSETS_SKIP_REASON), ELLIPTIC_ASSETS_SKIP_REASON
    )
    def test_elliptic_predictions_match_regression_fixture(self):
        display, positive, negative = score_evidence(
            self.elliptic_fixture,
            self.elliptic_bundle,
            model=self.elliptic_model,
        )
        self.assertEqual(
            list(display.columns),
            [
                "Row",
                "txId",
                "Source class",
                "Prediction",
                "Label",
                "Illicit_Probability",
            ],
        )
        self.assertEqual(display["txId"].tolist(), self.elliptic_expected["txId"].astype(str).tolist())
        self.assertEqual(
            display["Prediction"].tolist(), self.elliptic_expected["Prediction"].tolist()
        )
        self.assertEqual(display["Label"].tolist(), self.elliptic_expected["Label"].tolist())
        np.testing.assert_array_equal(
            display["Illicit_Probability"].to_numpy(),
            self.elliptic_expected["Illicit_Probability"].to_numpy(),
        )
        self.assertEqual(positive, int((self.elliptic_expected["Prediction"] == 1).sum()))
        self.assertEqual(negative, int((self.elliptic_expected["Prediction"] == 2).sum()))

    def test_bitcoinheist_columns_and_labels_match_fixture(self):
        display, positive, negative = score_evidence(
            self.bitcoin_fixture,
            self.bitcoin_bundle,
            model=self.bitcoin_model,
        )
        self.assertEqual(
            list(display.columns),
            [
                "Row",
                "address",
                "Source year",
                "Source day",
                "Source label",
                "Prediction",
                "Label",
                "Ransomware_Probability",
            ],
        )
        self.assertNotIn("Illicit_Probability", display.columns)
        self.assertEqual(
            display["Prediction"].tolist(), self.bitcoin_expected["Prediction"].tolist()
        )
        self.assertEqual(display["Label"].tolist(), self.bitcoin_expected["Label"].tolist())
        np.testing.assert_allclose(
            display["Ransomware_Probability"].to_numpy(),
            self.bitcoin_expected["Ransomware_Probability"].to_numpy(),
            rtol=0.0,
            atol=1e-12,
        )
        self.assertEqual(set(display["Label"].tolist()), {"Ransomware-associated", "Not labelled as ransomware"})
        self.assertEqual(positive, int((self.bitcoin_expected["Prediction"] == 1).sum()))
        self.assertEqual(negative, int((self.bitcoin_expected["Prediction"] == 0).sum()))

    @unittest.skipIf(
        bool(ELLIPTIC_BUNDLE_SKIP_REASON), ELLIPTIC_BUNDLE_SKIP_REASON
    )
    def test_mismatched_bitcoinheist_csv_is_rejected_for_elliptic(self):
        with self.assertRaises(ValueError) as elliptic_ctx:
            score_evidence(
                self.bitcoin_fixture,
                self.elliptic_bundle,
                model=self.elliptic_model,
            )
        self.assertIn("Invalid input columns", str(elliptic_ctx.exception))

    @unittest.skipIf(
        bool(ELLIPTIC_FIXTURE_SKIP_REASON), ELLIPTIC_FIXTURE_SKIP_REASON
    )
    def test_mismatched_elliptic_csv_is_rejected_for_bitcoinheist(self):
        with self.assertRaises(ValueError) as bitcoin_ctx:
            score_evidence(
                self.elliptic_fixture,
                self.bitcoin_bundle,
                model=self.bitcoin_model,
            )
        self.assertIn("Invalid input columns", str(bitcoin_ctx.exception))

    def test_optional_columns_are_not_required(self):
        bitcoin_required_only = self.bitcoin_fixture.loc[
            :, list(FEATURE_COLUMNS)
        ].copy()
        display, _, _ = score_evidence(
            bitcoin_required_only,
            self.bitcoin_bundle,
            model=self.bitcoin_model,
        )
        self.assertEqual(
            list(display.columns),
            ["Row", "Prediction", "Label", "Ransomware_Probability"],
        )


class TestDashboardApp(unittest.TestCase):
    def test_app_renders_public_bitcoinheist_default(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60)
        at.run()
        self.assertFalse(at.exception)
        selectboxes = [box for box in at.selectbox if box.key == "fg_dataset"]
        self.assertEqual(len(selectboxes), 1)
        self.assertEqual(
            list(selectboxes[0].options),
            ["BitcoinHeist Ransomware Addresses"],
        )
        self.assertEqual(selectboxes[0].value, "bitcoinheist")
        bitcoin_text = "\n".join(markdown.value for markdown in at.markdown)
        self.assertIn("BitcoinHeist Ransomware Addresses", bitcoin_text)
        self.assertIn("Ransomware_Probability", bitcoin_text)
        self.assertIn("Ransomware-associated", bitcoin_text)
        self.assertIn("length, weight, count, looped, neighbors, income", bitcoin_text)
        self.assertIn("0.7013", bitcoin_text)
        self.assertNotIn("Illicit_Probability", bitcoin_text)

    @unittest.skipIf(
        bool(ELLIPTIC_BUNDLE_SKIP_REASON), ELLIPTIC_BUNDLE_SKIP_REASON
    )
    def test_app_renders_elliptic_when_enabled(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60)
        at.run()
        self.assertFalse(at.exception)
        selectboxes = [box for box in at.selectbox if box.key == "fg_dataset"]
        self.assertEqual(len(selectboxes), 1)
        self.assertEqual(
            list(selectboxes[0].options),
            ["Elliptic Bitcoin Transactions", "BitcoinHeist Ransomware Addresses"],
        )
        selectboxes[0].select("Elliptic Bitcoin Transactions")
        at.run()
        self.assertFalse(at.exception)
        selected = [box for box in at.selectbox if box.key == "fg_dataset"][0]
        self.assertEqual(selected.value, "elliptic")
        elliptic_text = "\n".join(markdown.value for markdown in at.markdown)
        self.assertIn("Elliptic Bitcoin Transactions", elliptic_text)
        self.assertIn("Illicit_Probability", elliptic_text)
        self.assertIn("Illicit", elliptic_text)
        self.assertNotIn("Ransomware_Probability", elliptic_text)


if __name__ == "__main__":
    unittest.main()
