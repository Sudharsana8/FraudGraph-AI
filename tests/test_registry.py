import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.registry import DatasetRegistryError, load_registry
from tests.elliptic_support import elliptic_bundle_skip_reason

ELLIPTIC_BUNDLE_SKIP_REASON = elliptic_bundle_skip_reason()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def valid_registry():
    return {
        "registry_version": 1,
        "default_dataset": "elliptic",
        "datasets": {
            "elliptic": {
                "display_name": "Elliptic Bitcoin Transactions",
                "description": "Test entry",
                "metadata_path": "models/elliptic/metadata.json",
                "model_path": "models/fraud_detection_rf.pkl",
                "enabled": True,
            }
        },
    }


def valid_metadata(dataset_id="elliptic", model_path="models/fraud_detection_rf.pkl"):
    return {
        "dataset_id": dataset_id,
        "version": "v1",
        "display_name": "Elliptic Bitcoin Transactions",
        "target_name": "class",
        "positive_class": 1,
        "class_labels": {"1": "Illicit", "2": "Licit"},
        "score_column": "Illicit_Probability",
        "default_threshold": 0.9,
        "model_path": model_path,
        "input_mode": "model_ready",
        "feature_source": "model",
        "n_features": 166,
    }


class TestDatasetRegistry(unittest.TestCase):
    def test_loads_real_registry(self):
        registry = load_registry()
        self.assertEqual(registry.default_dataset, "bitcoinheist")
        self.assertEqual(registry.dataset_ids, ("elliptic", "bitcoinheist"))
        self.assertEqual(registry.list_datasets(), ("bitcoinheist",))
        self.assertEqual(
            registry.list_datasets(enabled_only=False),
            ("elliptic", "bitcoinheist"),
        )

        elliptic_entry = registry.get_entry("elliptic")
        self.assertEqual(
            elliptic_entry.display_name, "Elliptic Bitcoin Transactions"
        )
        self.assertFalse(elliptic_entry.enabled)
        self.assertTrue(elliptic_entry.metadata_path.is_file())
        self.assertEqual(
            elliptic_entry.model_path,
            (PROJECT_ROOT / "models" / "fraud_detection_rf.pkl").resolve(),
        )

        bitcoin_entry = registry.get_entry("bitcoinheist")
        self.assertEqual(
            bitcoin_entry.display_name, "BitcoinHeist Ransomware Addresses"
        )
        self.assertTrue(bitcoin_entry.enabled)
        self.assertTrue(bitcoin_entry.metadata_path.is_file())
        self.assertTrue(bitcoin_entry.model_path.is_file())
        self.assertEqual(
            bitcoin_entry.model_path,
            (
                PROJECT_ROOT / "models" / "bitcoinheist" / "bitcoinheist_rf.pkl"
            ).resolve(),
        )

    def test_real_registry_bundle_points_to_existing_model(self):
        registry = load_registry()
        bundle = registry.get_bundle("bitcoinheist")

        self.assertEqual(bundle.dataset_id, "bitcoinheist")
        self.assertEqual(
            bundle.model_path,
            (
                PROJECT_ROOT / "models" / "bitcoinheist" / "bitcoinheist_rf.pkl"
            ).resolve(),
        )
        self.assertEqual(bundle.positive_class, 1)
        self.assertEqual(
            bundle.class_labels,
            {0: "Not labelled as ransomware", 1: "Ransomware-associated"},
        )
        self.assertAlmostEqual(
            bundle.default_threshold, 0.7012923701753254, places=12
        )
        self.assertEqual(bundle.n_features, 6)
        self.assertIsNone(bundle.preprocessor_path)

    def test_disabled_elliptic_entry_is_not_listed_or_loadable(self):
        registry = load_registry()
        with self.assertRaises(DatasetRegistryError):
            registry.get_bundle("elliptic")
        with self.assertRaises(DatasetRegistryError):
            registry.get_bundle("elliptic", validate_files=False)

    @unittest.skipIf(
        bool(ELLIPTIC_BUNDLE_SKIP_REASON), ELLIPTIC_BUNDLE_SKIP_REASON
    )
    def test_elliptic_bundle_points_to_existing_model_when_enabled(self):
        registry = load_registry()
        bundle = registry.get_bundle("elliptic")

        self.assertEqual(bundle.dataset_id, "elliptic")
        self.assertEqual(
            bundle.model_path,
            (PROJECT_ROOT / "models" / "fraud_detection_rf.pkl").resolve(),
        )
        self.assertEqual(bundle.positive_class, 1)
        self.assertEqual(bundle.class_labels, {1: "Illicit", 2: "Licit"})
        self.assertEqual(bundle.default_threshold, 0.9)
        self.assertEqual(bundle.n_features, 166)
        self.assertIsNone(bundle.preprocessor_path)

    def test_unknown_dataset_raises(self):
        registry = load_registry()
        with self.assertRaises(DatasetRegistryError):
            registry.get_entry("missing")
        with self.assertRaises(DatasetRegistryError):
            registry.get_bundle("missing")

    def test_rejects_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "configs" / "datasets.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{bad json", encoding="utf-8")
            with self.assertRaises(DatasetRegistryError):
                load_registry(path, project_root=root)

    def test_rejects_missing_default_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = valid_registry()
            data["default_dataset"] = "missing"
            path = root / "configs" / "datasets.json"
            write_json(path, data)
            with self.assertRaises(DatasetRegistryError):
                load_registry(path, project_root=root)

    def test_rejects_missing_required_entry_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = valid_registry()
            del data["datasets"]["elliptic"]["model_path"]
            path = root / "configs" / "datasets.json"
            write_json(path, data)
            with self.assertRaises(DatasetRegistryError):
                load_registry(path, project_root=root)

    def test_rejects_path_outside_project_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = valid_registry()
            data["datasets"]["elliptic"]["metadata_path"] = "../metadata.json"
            path = root / "configs" / "datasets.json"
            write_json(path, data)
            with self.assertRaises(DatasetRegistryError):
                load_registry(path, project_root=root)

    def test_rejects_metadata_dataset_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "configs" / "datasets.json", valid_registry())
            write_json(
                root / "models" / "elliptic" / "metadata.json",
                valid_metadata(dataset_id="other"),
            )
            (root / "models" / "fraud_detection_rf.pkl").write_bytes(b"")
            registry = load_registry(
                root / "configs" / "datasets.json", project_root=root
            )
            with self.assertRaises(DatasetRegistryError):
                registry.get_bundle("elliptic")

    def test_rejects_model_path_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "configs" / "datasets.json", valid_registry())
            write_json(
                root / "models" / "elliptic" / "metadata.json",
                valid_metadata(model_path="models/other.pkl"),
            )
            (root / "models" / "fraud_detection_rf.pkl").write_bytes(b"")
            (root / "models" / "other.pkl").write_bytes(b"")
            registry = load_registry(
                root / "configs" / "datasets.json", project_root=root
            )
            with self.assertRaises(DatasetRegistryError):
                registry.get_bundle("elliptic")

    def test_rejects_missing_model_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "configs" / "datasets.json", valid_registry())
            write_json(
                root / "models" / "elliptic" / "metadata.json",
                valid_metadata(),
            )
            registry = load_registry(
                root / "configs" / "datasets.json", project_root=root
            )
            with self.assertRaises(DatasetRegistryError):
                registry.get_bundle("elliptic")


if __name__ == "__main__":
    unittest.main()
