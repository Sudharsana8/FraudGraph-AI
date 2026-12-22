import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard import load_dataset_assets, score_evidence
from src.datasets.registry import load_registry
from src.explainability import (
    ShapUnavailableError,
    clear_explainer_cache,
    explain_prediction,
    explanation_scale,
    get_explainer,
    global_feature_importance,
    shap_sample_limit,
)
from tests.elliptic_support import (
    elliptic_assets_skip_reason,
    elliptic_bundle_skip_reason,
)

FIXTURES = PROJECT_ROOT / "tests" / "fixtures"
ELLIPTIC_ASSETS_SKIP_REASON = elliptic_assets_skip_reason()
ELLIPTIC_BUNDLE_SKIP_REASON = elliptic_bundle_skip_reason()


class TestExplainabilityScales(unittest.TestCase):
    def test_scale_labels_are_distinct_and_explicit(self):
        elliptic = explanation_scale("elliptic")
        bitcoin = explanation_scale("bitcoinheist")

        self.assertEqual(elliptic["kind"], "probability")
        self.assertEqual(bitcoin["kind"], "log-odds")
        self.assertEqual(elliptic["label"], "Probability scale")
        self.assertEqual(bitcoin["label"], "Log-odds scale")
        self.assertIn("probability", elliptic["description"].lower())
        self.assertIn("log-odds", bitcoin["description"].lower())
        self.assertIn("not compare", bitcoin["description"].lower())
        self.assertNotEqual(elliptic["description"], bitcoin["description"])

    def test_sample_limits_are_bounded(self):
        self.assertEqual(shap_sample_limit("elliptic"), 50)
        self.assertEqual(shap_sample_limit("bitcoinheist"), 200)


class TestExplainabilityModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = load_registry()
        cls.bitcoin_bundle, cls.bitcoin_model, _ = load_dataset_assets(
            cls.registry, "bitcoinheist"
        )
        cls.bitcoin_fixture = pd.read_csv(FIXTURES / "bitcoinheist_regression.csv")
        cls.bitcoin_expected = pd.read_csv(
            FIXTURES / "bitcoinheist_regression_expected.csv"
        )
        if ELLIPTIC_BUNDLE_SKIP_REASON:
            cls.elliptic_bundle = None
            cls.elliptic_model = None
        else:
            cls.elliptic_bundle, cls.elliptic_model, _ = load_dataset_assets(
                cls.registry, "elliptic"
            )
        if ELLIPTIC_ASSETS_SKIP_REASON:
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

    def setUp(self):
        clear_explainer_cache()

    @unittest.skipIf(
        bool(ELLIPTIC_ASSETS_SKIP_REASON), ELLIPTIC_ASSETS_SKIP_REASON
    )
    def test_elliptic_individual_explanation_matches_probability(self):
        explanation = explain_prediction(
            self.elliptic_model,
            self.elliptic_bundle,
            self.elliptic_fixture,
            0,
        )
        expected_probability = float(
            self.elliptic_expected["Illicit_Probability"].iloc[0]
        )
        contributions = explanation.contributions["SHAP value"].to_numpy()

        self.assertEqual(explanation.scale_kind, "probability")
        self.assertEqual(explanation.scale_label, "Probability scale")
        self.assertEqual(len(explanation.contributions), 166)
        self.assertTrue(np.all(np.isfinite(contributions)))
        np.testing.assert_allclose(
            explanation.base_value + np.sum(contributions),
            expected_probability,
            rtol=0.0,
            atol=1e-6,
        )
        self.assertAlmostEqual(
            explanation.predicted_probability, expected_probability, places=6
        )
        absolute_values = np.abs(contributions)
        self.assertTrue(np.all(np.diff(absolute_values) <= 1e-12))
        self.assertTrue(
            explanation.contributions["Direction"]
            .str.contains("Illicit", regex=False)
            .all()
        )

    def test_bitcoinheist_individual_explanation_matches_log_odds(self):
        explanation = explain_prediction(
            self.bitcoin_model,
            self.bitcoin_bundle,
            self.bitcoin_fixture,
            0,
        )
        expected_probability = float(
            self.bitcoin_expected["Ransomware_Probability"].iloc[0]
        )
        contributions = explanation.contributions["SHAP value"].to_numpy()
        log_odds = explanation.base_value + np.sum(contributions)
        probability = 1.0 / (1.0 + np.exp(-log_odds))

        self.assertEqual(explanation.scale_kind, "log-odds")
        self.assertEqual(explanation.scale_label, "Log-odds scale")
        self.assertEqual(len(explanation.contributions), 6)
        self.assertTrue(np.all(np.isfinite(contributions)))
        np.testing.assert_allclose(
            probability,
            expected_probability,
            rtol=0.0,
            atol=1e-9,
        )
        self.assertAlmostEqual(
            explanation.predicted_probability, expected_probability, places=9
        )
        self.assertAlmostEqual(explanation.raw_score, log_odds, places=12)
        absolute_values = np.abs(contributions)
        self.assertTrue(np.all(np.diff(absolute_values) <= 1e-12))
        self.assertTrue(
            explanation.contributions["Direction"]
            .str.contains("Ransomware-associated", regex=False)
            .all()
        )

    @unittest.skipIf(
        bool(ELLIPTIC_ASSETS_SKIP_REASON), ELLIPTIC_ASSETS_SKIP_REASON
    )
    def test_tree_explainers_are_cached_per_model(self):
        first, first_index = get_explainer(
            self.elliptic_model, self.elliptic_bundle
        )
        second, second_index = get_explainer(
            self.elliptic_model, self.elliptic_bundle
        )

        self.assertIs(first, second)
        self.assertEqual(first_index, second_index)

        with patch(
            "src.explainability._load_shap",
            side_effect=ImportError("SHAP should not be imported again"),
        ) as loader:
            third, _ = get_explainer(self.elliptic_model, self.elliptic_bundle)
            loader.assert_not_called()
        self.assertIs(first, third)

    def test_global_importance_uses_bounded_sample_and_sorts(self):
        explanation = global_feature_importance(
            self.bitcoin_model,
            self.bitcoin_bundle,
            self.bitcoin_fixture,
            max_samples=4,
        )
        importance = explanation.importance["Mean absolute SHAP"].to_numpy()

        self.assertEqual(explanation.total_rows, len(self.bitcoin_fixture))
        self.assertEqual(explanation.sampled_rows, 4)
        self.assertEqual(explanation.sample_limit, 4)
        self.assertEqual(explanation.scale_kind, "log-odds")
        self.assertEqual(len(explanation.importance), 6)
        self.assertTrue(np.all(np.isfinite(importance)))
        self.assertTrue(np.all(np.diff(importance) <= 1e-12))

    def test_shap_failure_does_not_break_predictions(self):
        with patch(
            "src.explainability._load_shap",
            side_effect=ImportError("SHAP missing"),
        ):
            with self.assertRaises(ShapUnavailableError):
                explain_prediction(
                    self.bitcoin_model,
                    self.bitcoin_bundle,
                    self.bitcoin_fixture,
                    0,
                )
            display, _, _ = score_evidence(
                self.bitcoin_fixture,
                self.bitcoin_bundle,
                model=self.bitcoin_model,
            )

        self.assertEqual(
            display["Prediction"].tolist(),
            self.bitcoin_expected["Prediction"].tolist(),
        )
        np.testing.assert_allclose(
            display["Ransomware_Probability"].to_numpy(),
            self.bitcoin_expected["Ransomware_Probability"].to_numpy(),
            rtol=0.0,
            atol=1e-12,
        )


class TestExplainabilityApp(unittest.TestCase):
    def test_explainability_tab_renders_public_bitcoinheist_default(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(
            str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60
        )
        at.run()
        self.assertFalse(at.exception)
        tab_labels = [tab.label for tab in at.tabs]
        self.assertIn("04 · Explainability", tab_labels)
        selectboxes = [box for box in at.selectbox if box.key == "fg_dataset"]
        self.assertEqual(len(selectboxes), 1)
        self.assertEqual(
            list(selectboxes[0].options),
            ["BitcoinHeist Ransomware Addresses"],
        )
        self.assertEqual(selectboxes[0].value, "bitcoinheist")
        bitcoin_text = "\n".join(markdown.value for markdown in at.markdown)
        self.assertIn("Log-odds scale", bitcoin_text)
        self.assertIn("Do not compare", bitcoin_text)
        self.assertIn("No scored evidence to explain", bitcoin_text)

    @unittest.skipIf(
        bool(ELLIPTIC_BUNDLE_SKIP_REASON), ELLIPTIC_BUNDLE_SKIP_REASON
    )
    def test_explainability_tab_renders_elliptic_when_enabled(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(
            str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60
        )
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
        self.assertIn("Probability scale", elliptic_text)
        self.assertIn("No scored evidence to explain", elliptic_text)


if __name__ == "__main__":
    unittest.main()
