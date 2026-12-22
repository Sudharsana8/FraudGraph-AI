import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.bundle import BundleValidationError, ModelBundle
from tests.elliptic_support import elliptic_model_skip_reason

ELLIPTIC_MODEL_SKIP_REASON = elliptic_model_skip_reason()


def minimal_metadata():
    return {
        "dataset_id": "sample",
        "version": "v1",
        "display_name": "Sample Dataset",
        "task_type": "binary_classification",
        "target_name": "label",
        "positive_class": 1,
        "class_labels": {"0": "Negative", "1": "Positive"},
        "score_column": "Positive_Probability",
        "default_threshold": 0.5,
        "model_path": "models/fraud_detection_rf.pkl",
        "input_mode": "model_ready",
        "feature_source": "model",
        "n_features": 2,
    }


class TestModelBundle(unittest.TestCase):
    def test_loads_elliptic_metadata(self):
        metadata_path = PROJECT_ROOT / "models" / "elliptic" / "metadata.json"
        bundle = ModelBundle.from_json(metadata_path, project_root=PROJECT_ROOT)

        self.assertEqual(bundle.dataset_id, "elliptic")
        self.assertEqual(bundle.version, "v1")
        self.assertEqual(bundle.positive_class, 1)
        self.assertEqual(bundle.class_labels, {1: "Illicit", 2: "Licit"})
        self.assertEqual(bundle.score_column, "Illicit_Probability")
        self.assertEqual(
            bundle.output_columns,
            ("Prediction", "Label", "Illicit_Probability"),
        )
        self.assertEqual(bundle.default_threshold, 0.9)
        self.assertEqual(
            bundle.model_path,
            (PROJECT_ROOT / "models" / "fraud_detection_rf.pkl").resolve(),
        )
        self.assertIsNone(bundle.preprocessor_path)
        self.assertEqual(bundle.input_mode, "model_ready")
        self.assertEqual(bundle.id_column, "txId")
        self.assertEqual(bundle.optional_columns, ("txId", "class"))
        self.assertEqual(bundle.feature_source, "model")
        self.assertIsNone(bundle.feature_names)
        self.assertEqual(bundle.n_features, 166)
        self.assertEqual(bundle.metadata_path, metadata_path.resolve())

    @unittest.skipIf(
        bool(ELLIPTIC_MODEL_SKIP_REASON), ELLIPTIC_MODEL_SKIP_REASON
    )
    def test_elliptic_metadata_validates_local_model_artifact(self):
        metadata_path = PROJECT_ROOT / "models" / "elliptic" / "metadata.json"
        bundle = ModelBundle.from_json(metadata_path, project_root=PROJECT_ROOT)
        bundle.validate_files()

    def test_normalizes_string_class_keys_and_defaults(self):
        data = {
            "dataset_id": "sample",
            "version": "v1",
            "display_name": "Sample",
            "target_name": "fraud",
            "positive_class": "1",
            "class_labels": {"0": "No", "1": "Yes"},
            "score_column": "Fraud_Probability",
            "default_threshold": 0.25,
            "model_path": "models/fraud_detection_rf.pkl",
            "input_mode": "raw",
            "feature_source": "model",
            "n_features": 3,
        }
        bundle = ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

        self.assertEqual(bundle.class_labels, {0: "No", 1: "Yes"})
        self.assertEqual(bundle.positive_class, 1)
        self.assertEqual(
            bundle.output_columns,
            ("Prediction", "Label", "Fraud_Probability"),
        )
        self.assertEqual(bundle.task_type, "binary_classification")
        self.assertEqual(bundle.optional_columns, ())
        self.assertEqual(bundle.metrics, {})
        self.assertEqual(bundle.limitations, ())
        self.assertEqual(bundle.label_notes, "")

    def test_rejects_missing_required_field(self):
        data = minimal_metadata()
        del data["dataset_id"]
        with self.assertRaises(BundleValidationError):
            ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

    def test_rejects_invalid_thresholds(self):
        for value in (-0.01, 1.01, float("nan"), float("inf")):
            with self.subTest(value=value):
                data = minimal_metadata()
                data["default_threshold"] = value
                with self.assertRaises(BundleValidationError):
                    ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

        for value in (True, "0.5", None):
            with self.subTest(value=value):
                data = minimal_metadata()
                data["default_threshold"] = value
                with self.assertRaises(BundleValidationError):
                    ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

    def test_rejects_positive_class_missing_from_labels(self):
        data = minimal_metadata()
        data["positive_class"] = 3
        with self.assertRaises(BundleValidationError):
            ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

    def test_rejects_invalid_input_mode(self):
        data = minimal_metadata()
        data["input_mode"] = "stream"
        with self.assertRaises(BundleValidationError):
            ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

    def test_rejects_path_outside_project_root(self):
        data = minimal_metadata()
        data["model_path"] = "../outside.pkl"
        with self.assertRaises(BundleValidationError):
            ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

        data = minimal_metadata()
        data["model_path"] = "C:/outside/model.pkl"
        with self.assertRaises(BundleValidationError):
            ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

    def test_metadata_feature_names_are_validated(self):
        data = minimal_metadata()
        data["feature_source"] = "metadata"
        data["feature_names"] = ["feature_a", "feature_b"]
        data["n_features"] = 2
        bundle = ModelBundle.from_dict(data, project_root=PROJECT_ROOT)
        self.assertEqual(bundle.feature_names, ("feature_a", "feature_b"))

        data = copy.deepcopy(data)
        data["feature_names"] = ["feature_a"]
        with self.assertRaises(BundleValidationError):
            ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

        data = copy.deepcopy(data)
        data["feature_names"] = None
        with self.assertRaises(BundleValidationError):
            ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

    def test_model_feature_source_rejects_feature_names(self):
        data = minimal_metadata()
        data["feature_names"] = ["feature_a", "feature_b"]
        with self.assertRaises(BundleValidationError):
            ModelBundle.from_dict(data, project_root=PROJECT_ROOT)

    def test_validate_files_rejects_missing_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = minimal_metadata()
            data["model_path"] = "missing.pkl"
            bundle = ModelBundle.from_dict(data, project_root=root)
            with self.assertRaises(BundleValidationError):
                bundle.validate_files()

    def test_rejects_invalid_json_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json"
            path.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(BundleValidationError):
                ModelBundle.from_json(path, project_root=Path(tmp))

    def test_missing_metadata_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                ModelBundle.from_json(root / "metadata.json", project_root=root)


if __name__ == "__main__":
    unittest.main()
