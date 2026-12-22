from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_detection_rf.pkl"

DEFAULT_THRESHOLD = 0.90

ILLICIT_CLASS = 1
LICIT_CLASS = 2
CLASS_LABELS = {
    ILLICIT_CLASS: "Illicit",
    LICIT_CLASS: "Licit",
}

OPTIONAL_COLUMNS = ("txId", "class")
