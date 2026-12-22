import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.bitcoinheist import (
    FEATURE_COLUMNS,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    add_target,
    select_features,
)
from src.datasets.registry import load_registry
from src.models.bundle import ModelBundle
from src.models.predictor import predict_with_bundle


class StubBitcoinHeistEstimator:
    classes_ = np.array([0, 1])
    n_features_in_ = len(FEATURE_COLUMNS)
    feature_names_in_ = np.array(FEATURE_COLUMNS, dtype=object)

    def predict_proba(self, frame):
        positive = np.where(frame["weight"].to_numpy() >= 0.5, 0.9, 0.1)
        return np.column_stack([1.0 - positive, positive])


def make_raw_frame():
    rows = [
        {
            "address": "a1", "year": 2015, "day": 1, "length": 12,
            "weight": 0.4, "count": 3, "looped": 0, "neighbors": 2,
            "income": 100000000.0, "label": "white",
        },
        {
            "address": "a2", "year": 2016, "day": 2, "length": 20,
            "weight": 0.9, "count": 5, "looped": 1, "neighbors": 4,
            "income": 200000000.0, "label": "princetonCerber",
        },
    ]
    return pd.DataFrame(rows)


class TestBitcoinHeistRegistry(unittest.TestCase):
    def test_registry_uses_public_bitcoinheist_default_and_disabled_elliptic_entry(self):
        registry = load_registry()
        self.assertEqual(registry.default_dataset, "bitcoinheist")
        self.assertEqual(registry.dataset_ids, ("elliptic", "bitcoinheist"))
        self.assertEqual(registry.list_datasets(), ("bitcoinheist",))
        self.assertFalse(registry.get_entry("elliptic").enabled)

    def test_bitcoinheist_entry_paths_and_metadata(self):
        registry = load_registry()
        entry = registry.get_entry("bitcoinheist")
        self.assertEqual(entry.display_name, "BitcoinHeist Ransomware Addresses")
        self.assertTrue(entry.enabled)
        self.assertTrue(entry.metadata_path.is_file())
        self.assertEqual(
            entry.model_path,
            (PROJECT_ROOT / "models" / "bitcoinheist" / "bitcoinheist_rf.pkl").resolve(),
        )

        bundle = ModelBundle.from_json(
            entry.metadata_path, project_root=PROJECT_ROOT
        )
        self.assertEqual(bundle.dataset_id, "bitcoinheist")
        self.assertEqual(bundle.task_type, "binary_classification")
        self.assertEqual(bundle.positive_class, POSITIVE_CLASS)
        self.assertEqual(bundle.negative_class, NEGATIVE_CLASS)
        self.assertEqual(bundle.class_labels[1], "Ransomware-associated")
        self.assertEqual(bundle.class_labels[0], "Not labelled as ransomware")
        self.assertEqual(bundle.score_column, "Ransomware_Probability")
        self.assertEqual(
            bundle.output_columns,
            ("Prediction", "Label", "Ransomware_Probability"),
        )
        self.assertEqual(bundle.feature_names, FEATURE_COLUMNS)
        self.assertEqual(bundle.n_features, len(FEATURE_COLUMNS))
        self.assertEqual(bundle.input_mode, "model_ready")
        self.assertEqual(
            bundle.optional_columns, ("address", "year", "day", "label")
        )

    def test_registry_bundle_without_artifact_validation(self):
        registry = load_registry()
        bundle = registry.get_bundle("bitcoinheist", validate_files=False)
        self.assertEqual(bundle.dataset_id, "bitcoinheist")

    def test_registry_loads_trained_artifact(self):
        registry = load_registry()
        bundle = registry.get_bundle("bitcoinheist")
        estimator = bundle.load_estimator()
        self.assertEqual(list(estimator.classes_), [0, 1])
        self.assertEqual(estimator.n_features_in_, len(FEATURE_COLUMNS))
        self.assertEqual(tuple(estimator.feature_names_in_), FEATURE_COLUMNS)

    def test_generic_prediction_with_bitcoinheist_bundle(self):
        registry = load_registry()
        bundle = registry.get_bundle("bitcoinheist", validate_files=False)
        raw = make_raw_frame()
        self.assertEqual(tuple(select_features(raw).columns), FEATURE_COLUMNS)
        self.assertEqual(add_target(raw)["is_ransomware"].tolist(), [0, 1])

        result = predict_with_bundle(
            raw, bundle, model=StubBitcoinHeistEstimator()
        )
        self.assertEqual(
            list(result.columns),
            ["Prediction", "Label", "Ransomware_Probability"],
        )
        self.assertEqual(result["Prediction"].tolist(), [0, 1])
        self.assertEqual(
            result["Label"].tolist(),
            ["Not labelled as ransomware", "Ransomware-associated"],
        )
        self.assertEqual(
            result["Ransomware_Probability"].tolist(), [0.1, 0.9]
        )
        self.assertEqual(list(result.index), list(raw.index))
