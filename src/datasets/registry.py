from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from src.models.bundle import BundleValidationError, ModelBundle

REGISTRY_VERSION = 1


class DatasetRegistryError(ValueError):
    """Raised when the dataset registry cannot be loaded or used."""


def _non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetRegistryError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _resolve_relative_path(value: Any, field_name: str, project_root: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise DatasetRegistryError(f"{field_name} must be a non-empty relative path.")
    path = Path(value.strip())
    if path.is_absolute():
        raise DatasetRegistryError(f"{field_name} must be relative to the project root.")
    root = project_root.resolve()
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise DatasetRegistryError(
            f"{field_name} must stay inside the project root."
        ) from exc
    return resolved


@dataclass(frozen=True)
class DatasetRegistryEntry:
    dataset_id: str
    display_name: str
    description: str
    metadata_path: Path
    model_path: Path
    enabled: bool = True


class DatasetRegistry:
    def __init__(
        self,
        entries: Mapping[str, DatasetRegistryEntry],
        default_dataset: str,
        project_root: Path | str,
        registry_path: Path | str | None = None,
    ) -> None:
        if not entries:
            raise DatasetRegistryError("Registry must contain at least one dataset.")
        if default_dataset not in entries:
            raise DatasetRegistryError(
                f"default_dataset {default_dataset!r} is not in the registry."
            )
        if not entries[default_dataset].enabled:
            raise DatasetRegistryError(
                f"default_dataset {default_dataset!r} is disabled."
            )

        self._entries = dict(entries)
        self.default_dataset = default_dataset
        self.project_root = Path(project_root).resolve()
        self.registry_path = (
            Path(registry_path).resolve() if registry_path is not None else None
        )

    @property
    def dataset_ids(self) -> tuple[str, ...]:
        return tuple(self._entries.keys())

    def list_datasets(self, *, enabled_only: bool = True) -> tuple[str, ...]:
        return tuple(
            dataset_id
            for dataset_id, entry in self._entries.items()
            if entry.enabled or not enabled_only
        )

    def get_entry(self, dataset_id: str) -> DatasetRegistryEntry:
        try:
            return self._entries[dataset_id]
        except KeyError:
            raise DatasetRegistryError(
                f"Unknown dataset: {dataset_id!r}."
            ) from None

    def get_bundle(
        self, dataset_id: str, *, validate_files: bool = True
    ) -> ModelBundle:
        entry = self.get_entry(dataset_id)
        if not entry.enabled:
            raise DatasetRegistryError(f"Dataset {dataset_id!r} is disabled.")
        if not entry.metadata_path.is_file():
            raise DatasetRegistryError(
                f"Metadata file not found for dataset {dataset_id!r}: "
                f"{entry.metadata_path}"
            )

        try:
            bundle = ModelBundle.from_json(
                entry.metadata_path, project_root=self.project_root
            )
        except (BundleValidationError, OSError) as exc:
            raise DatasetRegistryError(
                f"Invalid metadata for dataset {dataset_id!r}: {exc}"
            ) from exc

        if bundle.dataset_id != dataset_id:
            raise DatasetRegistryError(
                f"Metadata dataset_id {bundle.dataset_id!r} does not match "
                f"registry key {dataset_id!r}."
            )
        if bundle.model_path != entry.model_path:
            raise DatasetRegistryError(
                f"Model path mismatch for dataset {dataset_id!r}."
            )

        if validate_files:
            try:
                bundle.validate_artifact()
            except BundleValidationError as exc:
                raise DatasetRegistryError(
                    f"Invalid model artifact for dataset {dataset_id!r}: {exc}"
                ) from exc

        return bundle


def load_registry(
    registry_path: Path | str | None = None,
    *,
    project_root: Path | str | None = None,
) -> DatasetRegistry:
    root = (
        Path(project_root).resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    path = (
        Path(registry_path)
        if registry_path is not None
        else root / "configs" / "datasets.json"
    )
    if not path.is_absolute():
        path = (root / path).resolve()
    else:
        path = path.resolve()

    if not path.is_file():
        raise DatasetRegistryError(f"Registry file not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetRegistryError(
            f"Registry file is not valid JSON: {path}"
        ) from exc

    if not isinstance(raw, Mapping):
        raise DatasetRegistryError("Registry file must contain a JSON object.")

    version = raw.get("registry_version")
    if isinstance(version, bool) or version != REGISTRY_VERSION:
        raise DatasetRegistryError(
            f"registry_version must be {REGISTRY_VERSION}."
        )

    datasets_raw = raw.get("datasets")
    if not isinstance(datasets_raw, Mapping) or not datasets_raw:
        raise DatasetRegistryError("datasets must be a non-empty mapping.")

    entries: dict[str, DatasetRegistryEntry] = {}
    for dataset_id, item in datasets_raw.items():
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise DatasetRegistryError("Dataset IDs must be non-empty strings.")
        if not isinstance(item, Mapping):
            raise DatasetRegistryError(
                f"Registry entry for {dataset_id!r} must be a JSON object."
            )

        display_name = _non_empty_str(
            item.get("display_name"),
            f"datasets.{dataset_id}.display_name",
        )
        description = item.get("description", "")
        if not isinstance(description, str):
            raise DatasetRegistryError(
                f"datasets.{dataset_id}.description must be a string."
            )

        metadata_path = _resolve_relative_path(
            item.get("metadata_path"),
            f"datasets.{dataset_id}.metadata_path",
            root,
        )
        model_path = _resolve_relative_path(
            item.get("model_path"),
            f"datasets.{dataset_id}.model_path",
            root,
        )

        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise DatasetRegistryError(
                f"datasets.{dataset_id}.enabled must be a boolean."
            )

        entries[dataset_id] = DatasetRegistryEntry(
            dataset_id=dataset_id,
            display_name=display_name,
            description=description.strip(),
            metadata_path=metadata_path,
            model_path=model_path,
            enabled=enabled,
        )

    default_dataset = raw.get("default_dataset")
    if not isinstance(default_dataset, str) or default_dataset not in entries:
        raise DatasetRegistryError(
            f"default_dataset {default_dataset!r} is not present in datasets."
        )
    if not entries[default_dataset].enabled:
        raise DatasetRegistryError(
            f"default_dataset {default_dataset!r} must be enabled."
        )

    return DatasetRegistry(
        entries,
        default_dataset,
        root,
        registry_path=path,
    )
