from __future__ import annotations

import json
import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import joblib

VALID_INPUT_MODES = ("model_ready", "raw")
VALID_FEATURE_SOURCES = ("model", "metadata")
SUPPORTED_TASK_TYPES = ("binary_classification",)


class BundleValidationError(ValueError):
    """Raised when model metadata or an estimator does not satisfy the bundle contract."""


def _non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BundleValidationError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BundleValidationError(f"{field_name} must be a positive integer.")
    return value


def _normalize_key(value: Any, field_name: str) -> int | str:
    if isinstance(value, bool):
        raise BundleValidationError(f"{field_name} must not be a boolean.")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise BundleValidationError(f"{field_name} must not be empty.")
        try:
            return int(text)
        except ValueError:
            return text
    raise BundleValidationError(f"{field_name} keys must be integers or strings.")


def _resolve_relative_path(value: Any, field_name: str, project_root: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise BundleValidationError(f"{field_name} must be a non-empty relative path.")
    path = Path(value.strip())
    if path.is_absolute():
        raise BundleValidationError(f"{field_name} must be relative to the project root.")
    root = project_root.resolve()
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise BundleValidationError(f"{field_name} must stay inside the project root.") from exc
    return resolved


def _string_tuple(value: Any, field_name: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    if value is None:
        result: tuple[str, ...] = ()
    elif isinstance(value, (list, tuple)):
        result = tuple(_non_empty_str(item, f"{field_name} item") for item in value)
    else:
        raise BundleValidationError(f"{field_name} must be a list of strings.")
    if not allow_empty and not result:
        raise BundleValidationError(f"{field_name} must not be empty.")
    if len(result) != len(set(result)):
        raise BundleValidationError(f"{field_name} contains duplicate entries.")
    return result


@dataclass(frozen=True)
class ModelBundle:
    dataset_id: str
    version: str
    display_name: str
    task_type: str
    target_name: str
    target_description: str
    positive_class: int | str
    class_labels: Mapping[int | str, str]
    score_column: str
    output_columns: tuple[str, ...]
    default_threshold: float
    model_path: Path
    preprocessor_path: Path | None
    input_mode: str
    id_column: str | None
    optional_columns: tuple[str, ...]
    feature_source: str
    feature_names: tuple[str, ...] | None
    n_features: int
    metrics: Mapping[str, Any]
    limitations: tuple[str, ...]
    label_notes: str
    metadata_path: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "class_labels", MappingProxyType(dict(self.class_labels))
        )
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def validate_files(self) -> None:
        if not self.model_path.is_file():
            raise BundleValidationError(f"Model file not found: {self.model_path}")
        if self.preprocessor_path is not None and not self.preprocessor_path.is_file():
            raise BundleValidationError(
                f"Preprocessor file not found: {self.preprocessor_path}"
            )

    def _extract_feature_names(self, estimator) -> tuple[str, ...] | None:
        if not hasattr(estimator, "feature_names_in_"):
            return None
        raw_names = list(estimator.feature_names_in_)
        if len(raw_names) != self.n_features:
            raise BundleValidationError(
                f"Estimator feature_names_in_ has {len(raw_names)} names but "
                f"bundle n_features is {self.n_features}."
            )
        if not raw_names or not all(
            isinstance(name, str) and name.strip() for name in raw_names
        ):
            raise BundleValidationError(
                "Estimator feature_names_in_ is empty or contains non-string entries."
            )
        if len(raw_names) != len(set(raw_names)):
            raise BundleValidationError(
                "Estimator feature_names_in_ contains duplicate names."
            )
        return tuple(raw_names)

    def resolve_feature_names(self, estimator) -> list[str]:
        if self.feature_names is not None:
            return list(self.feature_names)
        names = self._extract_feature_names(estimator)
        if names is None:
            raise BundleValidationError(
                "Estimator does not expose feature_names_in_ and bundle has no feature_names."
            )
        return list(names)

    def class_index(self, estimator, class_value: int | str) -> int:
        target = _normalize_key(class_value, "class_value")
        for index, raw_class in enumerate(estimator.classes_):
            if _normalize_key(raw_class, "estimator.classes_") == target:
                return index
        raise BundleValidationError(
            f"Class {class_value!r} is not present in estimator classes."
        )

    @property
    def negative_class(self) -> int | str:
        if self.task_type != "binary_classification":
            raise BundleValidationError(
                "negative_class is only defined for binary_classification."
            )
        others = [key for key in self.class_labels if key != self.positive_class]
        if len(others) != 1:
            raise BundleValidationError(
                "binary_classification requires exactly one negative class."
            )
        return others[0]

    def validate_estimator(self, estimator) -> None:
        if not hasattr(estimator, "predict_proba") or not callable(
            getattr(estimator, "predict_proba")
        ):
            raise BundleValidationError(
                "Estimator does not expose a callable predict_proba."
            )
        if not hasattr(estimator, "classes_"):
            raise BundleValidationError("Estimator does not expose classes_.")

        raw_classes = list(estimator.classes_)
        if not raw_classes:
            raise BundleValidationError("Estimator classes_ is empty.")
        normalized_classes = [
            _normalize_key(value, "estimator.classes_") for value in raw_classes
        ]
        if len(normalized_classes) != len(set(normalized_classes)):
            raise BundleValidationError(
                f"Estimator classes_ contains duplicate classes: {raw_classes}."
            )

        configured_classes = list(self.class_labels.keys())
        if set(normalized_classes) != set(configured_classes):
            raise BundleValidationError(
                f"Estimator classes {raw_classes} do not match configured "
                f"class_labels {configured_classes}."
            )
        if self.positive_class not in normalized_classes:
            raise BundleValidationError(
                f"Configured positive_class {self.positive_class!r} is not in "
                f"estimator classes {raw_classes}."
            )

        if not hasattr(estimator, "n_features_in_"):
            raise BundleValidationError("Estimator does not expose n_features_in_.")
        n_features_in = estimator.n_features_in_
        if isinstance(n_features_in, bool) or not isinstance(
            n_features_in, numbers.Integral
        ):
            raise BundleValidationError(
                f"Estimator n_features_in_ is not an integer: {n_features_in!r}."
            )
        if int(n_features_in) != self.n_features:
            raise BundleValidationError(
                f"Estimator n_features_in_ is {int(n_features_in)} but bundle "
                f"n_features is {self.n_features}."
            )

        model_feature_names = self._extract_feature_names(estimator)
        if model_feature_names is None:
            if self.feature_names is None:
                raise BundleValidationError(
                    "Estimator does not expose feature_names_in_ and bundle has no "
                    "feature_names."
                )
        elif self.feature_names is not None and model_feature_names != tuple(
            self.feature_names
        ):
            raise BundleValidationError(
                "Estimator feature_names_in_ does not match configured feature_names."
            )

    def load_estimator(self):
        self.validate_files()
        try:
            estimator = joblib.load(self.model_path)
        except Exception as exc:
            raise BundleValidationError(
                f"Model file could not be loaded: {self.model_path}"
            ) from exc
        self.validate_estimator(estimator)
        return estimator

    def validate_artifact(self) -> None:
        self.load_estimator()

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        project_root: Path | str,
        metadata_path: Path | str | None = None,
    ) -> ModelBundle:
        if not isinstance(data, Mapping):
            raise BundleValidationError("Bundle metadata must be a JSON object.")

        required = (
            "dataset_id",
            "version",
            "display_name",
            "target_name",
            "positive_class",
            "class_labels",
            "score_column",
            "default_threshold",
            "model_path",
            "input_mode",
            "feature_source",
            "n_features",
        )
        missing = [field for field in required if field not in data]
        if missing:
            raise BundleValidationError(
                "Missing required bundle fields: " + ", ".join(missing) + "."
            )

        root = Path(project_root)

        dataset_id = _non_empty_str(data["dataset_id"], "dataset_id")
        version = _non_empty_str(data["version"], "version")
        display_name = _non_empty_str(data["display_name"], "display_name")
        task_type = _non_empty_str(
            data.get("task_type", "binary_classification"), "task_type"
        )
        if task_type not in SUPPORTED_TASK_TYPES:
            raise BundleValidationError(
                f"task_type must be one of {SUPPORTED_TASK_TYPES}, got {task_type!r}."
            )
        target_name = _non_empty_str(data["target_name"], "target_name")

        target_description = data.get("target_description", "")
        if not isinstance(target_description, str):
            raise BundleValidationError("target_description must be a string.")
        target_description = target_description.strip()

        raw_labels = data["class_labels"]
        if not isinstance(raw_labels, Mapping) or not raw_labels:
            raise BundleValidationError("class_labels must be a non-empty mapping.")
        class_labels: dict[int | str, str] = {}
        for raw_key, raw_label in raw_labels.items():
            key = _normalize_key(raw_key, "class_labels")
            if key in class_labels:
                raise BundleValidationError(
                    f"class_labels contains duplicate key: {key!r}."
                )
            class_labels[key] = _non_empty_str(
                raw_label, f"class_labels[{raw_key!r}]"
            )
        if task_type == "binary_classification" and len(class_labels) != 2:
            raise BundleValidationError(
                "binary_classification requires exactly two class_labels."
            )

        positive_class = _normalize_key(data["positive_class"], "positive_class")
        if positive_class not in class_labels:
            raise BundleValidationError(
                f"positive_class {positive_class!r} is not present in class_labels."
            )

        score_column = _non_empty_str(data["score_column"], "score_column")

        threshold_raw = data["default_threshold"]
        if isinstance(threshold_raw, bool) or not isinstance(threshold_raw, numbers.Real):
            raise BundleValidationError(
                "default_threshold must be a real number between 0 and 1."
            )
        threshold = float(threshold_raw)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise BundleValidationError(
                "default_threshold must be a finite number between 0 and 1."
            )

        model_path = _resolve_relative_path(data["model_path"], "model_path", root)

        preprocessor_raw = data.get("preprocessor_path")
        if preprocessor_raw is None:
            preprocessor_path = None
        else:
            preprocessor_path = _resolve_relative_path(
                preprocessor_raw, "preprocessor_path", root
            )

        input_mode = _non_empty_str(data["input_mode"], "input_mode")
        if input_mode not in VALID_INPUT_MODES:
            raise BundleValidationError(
                f"input_mode must be one of {VALID_INPUT_MODES}, got {input_mode!r}."
            )

        id_raw = data.get("id_column")
        if id_raw is None or (isinstance(id_raw, str) and not id_raw.strip()):
            id_column = None
        else:
            id_column = _non_empty_str(id_raw, "id_column")

        optional_columns = _string_tuple(
            data.get("optional_columns", []), "optional_columns"
        )

        feature_source = _non_empty_str(
            data["feature_source"], "feature_source"
        )
        if feature_source not in VALID_FEATURE_SOURCES:
            raise BundleValidationError(
                "feature_source must be one of "
                f"{VALID_FEATURE_SOURCES}, got {feature_source!r}."
            )

        n_features = _positive_int(data["n_features"], "n_features")
        raw_feature_names = data.get("feature_names")
        if feature_source == "model":
            if raw_feature_names not in (None, []):
                raise BundleValidationError(
                    "feature_names must be null when feature_source is 'model'."
                )
            feature_names = None
        else:
            if raw_feature_names is None:
                raise BundleValidationError(
                    "feature_names is required when feature_source is 'metadata'."
                )
            feature_names = _string_tuple(
                raw_feature_names, "feature_names", allow_empty=False
            )
            if len(feature_names) != n_features:
                raise BundleValidationError(
                    f"n_features is {n_features} but feature_names has "
                    f"{len(feature_names)} entries."
                )

        output_columns = _string_tuple(
            data.get("output_columns", []), "output_columns"
        )
        if not output_columns:
            output_columns = ("Prediction", "Label", score_column)
        expected_columns = ("Prediction", "Label", score_column)
        if tuple(output_columns) != expected_columns:
            raise BundleValidationError(
                f"output_columns must be {list(expected_columns)} for the current "
                "prediction contract."
            )

        metrics_raw = data.get("metrics", {})
        if not isinstance(metrics_raw, Mapping):
            raise BundleValidationError("metrics must be a mapping.")
        metrics = dict(metrics_raw)

        limitations = _string_tuple(data.get("limitations", []), "limitations")

        label_notes = data.get("label_notes", "")
        if not isinstance(label_notes, str):
            raise BundleValidationError("label_notes must be a string.")
        label_notes = label_notes.strip()

        resolved_metadata_path = (
            Path(metadata_path).resolve() if metadata_path is not None else None
        )

        return cls(
            dataset_id=dataset_id,
            version=version,
            display_name=display_name,
            task_type=task_type,
            target_name=target_name,
            target_description=target_description,
            positive_class=positive_class,
            class_labels=class_labels,
            score_column=score_column,
            output_columns=output_columns,
            default_threshold=threshold,
            model_path=model_path,
            preprocessor_path=preprocessor_path,
            input_mode=input_mode,
            id_column=id_column,
            optional_columns=optional_columns,
            feature_source=feature_source,
            feature_names=feature_names,
            n_features=n_features,
            metrics=metrics,
            limitations=limitations,
            label_notes=label_notes,
            metadata_path=resolved_metadata_path,
        )

    @classmethod
    def from_json(
        cls,
        path: Path | str,
        *,
        project_root: Path | str | None = None,
    ) -> ModelBundle:
        root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )
        metadata_path = Path(path)
        if not metadata_path.is_absolute():
            metadata_path = (root / metadata_path).resolve()
        else:
            metadata_path = metadata_path.resolve()

        if not metadata_path.is_file():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        try:
            raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise BundleValidationError(
                f"Metadata file is not valid JSON: {metadata_path}"
            ) from exc

        return cls.from_dict(raw, project_root=root, metadata_path=metadata_path)
