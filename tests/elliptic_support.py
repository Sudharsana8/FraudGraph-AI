from __future__ import annotations

from pathlib import Path

from src.config import MODEL_PATH
from src.datasets.registry import load_registry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ELLIPTIC_FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "elliptic_regression.csv"
ELLIPTIC_EXPECTED_PATH = (
    PROJECT_ROOT / "tests" / "fixtures" / "elliptic_regression_expected.csv"
)


def elliptic_model_skip_reason() -> str:
    if MODEL_PATH.is_file():
        return ""
    return f"Elliptic model artifact not found: {MODEL_PATH}"


def elliptic_fixture_skip_reason() -> str:
    missing = [
        str(path)
        for path in (ELLIPTIC_FIXTURE_PATH, ELLIPTIC_EXPECTED_PATH)
        if not path.is_file()
    ]
    if not missing:
        return ""
    return "Elliptic fixture not found: " + ", ".join(missing)


def elliptic_unavailable_reasons(*, include_fixtures: bool) -> list[str]:
    entry = load_registry().get_entry("elliptic")
    reasons: list[str] = []
    if not entry.enabled:
        reasons.append("Elliptic registry entry is disabled")
    if not entry.metadata_path.is_file():
        reasons.append(f"Elliptic metadata not found: {entry.metadata_path}")
    if not entry.model_path.is_file():
        reasons.append(f"Elliptic model artifact not found: {entry.model_path}")
    if include_fixtures:
        fixture_reason = elliptic_fixture_skip_reason()
        if fixture_reason:
            reasons.append(fixture_reason)
    return reasons


def elliptic_bundle_skip_reason() -> str:
    return "; ".join(elliptic_unavailable_reasons(include_fixtures=False))


def elliptic_assets_skip_reason() -> str:
    return "; ".join(elliptic_unavailable_reasons(include_fixtures=True))


def elliptic_model_available() -> bool:
    return not elliptic_model_skip_reason()


def elliptic_fixtures_available() -> bool:
    return not elliptic_fixture_skip_reason()


def elliptic_bundle_available() -> bool:
    return not elliptic_bundle_skip_reason()


def elliptic_assets_available() -> bool:
    return not elliptic_assets_skip_reason()
