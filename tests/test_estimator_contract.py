import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.registry import DatasetRegistryError, load_registry
from src.models.bundle import BundleValidationError, ModelBundle
from tests.elliptic_support import elliptic_bundle_skip_reason

ELLIPTIC_BUNDLE_SKIP_REASON = elliptic_bundle_skip_reason()


class StubEstimator:
    def __init__(self, classes=(1, 2), n_features=2, feature_names=("f1", "f2")):
        self.classes_ = np.array(classes)
        self.n_features_in_ = n_features
        if feature_names is not None:
            self.feature_names_in_ = np.array(feature_names, dtype=object)

    def predict_proba(self, frame):
        return np.full((len(frame), len(self.classes_)), 0.5)


class MissingPredictProbaEstimator:
    def __init__(self):
        self.classes_ = np.array([1, 2])
        self.n_features_in_ = 2
        self.feature_names_in_ = np.array(["f1", "f2"], dtype=object)
        self.predict_proba = None


def make_metadata(**overrides):
    data = {
        "dataset_id": "sample",
        "version": "v1",
        "display_name": "Sample",
        "task_type": "binary_classification",
        "target_name": "label",
        "positive_class": 1,
        "class_labels": {"1": "Positive", "2": "Negative"},
        "score_column": "Positive_Probability",
        "default_threshold": 0.5,
        "model_path": "models/fraud_detection_rf.pkl",
        "input_mode": "model_ready",
        "feature_source": "metadata",
        "feature_names": ["f1", "f2"],
        "n_features": 2,
    }
    data.update(overrides)
    return data


def make_bundle(**overrides):
    return ModelBundle.from_dict(
        make_metadata(**overrides), project_root=PROJECT_ROOT
    )


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class TestEstimatorContract(unittest.TestCase):
    @unittest.skipIf(
        bool(ELLIPTIC_BUNDLE_SKIP_REASON), ELLIPTIC_BUNDLE_SKIP_REASON
    )
    def test_elliptic_bundle_loads_and_validates_estimator(self):
        bundle = load_registry().get_bundle("elliptic")
        estimator = bundle.load_estimator()

        self.assertEqual(type(estimator).__name__, "RandomForestClassifier")
        self.assertEqual(estimator.n_features_in_, 166)
        self.assertEqual(list(estimator.classes_), [1, 2])
        self.assertEqual(len(bundle.resolve_feature_names(estimator)), 166)
        bundle.validate_estimator(estimator)

    def test_valid_stub_estimator_passes(self):
        bundle = make_bundle()
        estimator = StubEstimator()
        bundle.validate_estimator(estimator)
        self.assertEqual(bundle.resolve_feature_names(estimator), ["f1", "f2"])

    def test_rejects_missing_predict_proba(self):
        bundle = make_bundle()
        with self.assertRaises(BundleValidationError):
            bundle.validate_estimator(MissingPredictProbaEstimator())

    def test_rejects_missing_classes(self):
        estimator = type(
            "NoClasses",
            (),
            {
                "predict_proba": lambda self, frame: np.zeros((len(frame), 2)),
                "n_features_in_": 2,
                "feature_names_in_": np.array(["f1", "f2"], dtype=object),
            },
        )()
        bundle = make_bundle()
        with self.assertRaises(BundleValidationError):
            bundle.validate_estimator(estimator)

    def test_rejects_estimator_classes_mismatch(self):
        bundle = make_bundle()
        estimator = StubEstimator(classes=(1, 3))
        with self.assertRaises(BundleValidationError):
            bundle.validate_estimator(estimator)

    def test_rejects_n_features_mismatch(self):
        bundle = make_bundle()
        estimator = StubEstimator(n_features=3, feature_names=("f1", "f2", "f3"))
        with self.assertRaises(BundleValidationError):
            bundle.validate_estimator(estimator)

    def test_rejects_feature_names_mismatch(self):
        bundle = make_bundle()
        estimator = StubEstimator(feature_names=("f1", "other"))
        with self.assertRaises(BundleValidationError):
            bundle.validate_estimator(estimator)

    def test_rejects_missing_feature_names_for_model_schema(self):
        bundle = make_bundle(feature_source="model", feature_names=None)
        estimator = StubEstimator(feature_names=None)
        with self.assertRaises(BundleValidationError):
            bundle.validate_estimator(estimator)

    def test_rejects_unsupported_task_type(self):
        for task_type in ("regression", "multiclass_classification"):
            with self.subTest(task_type=task_type):
                with self.assertRaises(BundleValidationError):
                    make_bundle(task_type=task_type)

    def test_rejects_non_binary_class_labels(self):
        with self.assertRaises(BundleValidationError):
            make_bundle(class_labels={"1": "A", "2": "B", "3": "C"})

    def test_mappings_are_immutable(self):
        bundle = make_bundle(metrics={"test_score": 0.5})
        with self.assertRaises(TypeError):
            bundle.class_labels[1] = "Changed"
        with self.assertRaises(TypeError):
            bundle.metrics["test_score"] = 0.9

    def test_rejects_corrupt_model_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.joblib").write_bytes(b"not a valid model")
            bundle = ModelBundle.from_dict(
                make_metadata(
                    model_path="model.joblib",
                    feature_source="model",
                    feature_names=None,
                ),
                project_root=root,
            )
            with self.assertRaises(BundleValidationError):
                bundle.load_estimator()

    def test_registry_rejects_corrupt_model_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "configs" / "datasets.json",
                {
                    "registry_version": 1,
                    "default_dataset": "elliptic",
                    "datasets": {
                        "elliptic": {
                            "display_name": "Elliptic",
                            "metadata_path": "models/elliptic/metadata.json",
                            "model_path": "models/model.joblib",
                            "enabled": True,
                        }
                    },
                },
            )
            write_json(
                root / "models" / "elliptic" / "metadata.json",
                make_metadata(
                    model_path="models/model.joblib",
                    feature_source="model",
                    feature_names=None,
                    n_features=2,
                ),
            )
            (root / "models" / "model.joblib").write_bytes(b"corrupt")
            registry = load_registry(
                root / "configs" / "datasets.json", project_root=root
            )
            with self.assertRaises(DatasetRegistryError):
                registry.get_bundle("elliptic")


if __name__ == "__main__":
    unittest.main()
