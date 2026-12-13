"""Safe discovery and loading of the project's original saved pipelines.

The artifacts were produced with scikit-learn 1.6.1.  They contain an internal
``sklearn.compose._column_transformer._RemainderColsList`` object that was
removed from scikit-learn 1.7.  We register a behaviour-compatible shim before
unpickling so the original files can be used unchanged.  The files themselves
are never rewritten, moved, copied, or retrained.
"""

from __future__ import annotations

import collections
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Compatibility shim must exist before joblib.load() unpickles a pipeline.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - version dependent
    import sklearn.compose._column_transformer as _ct

    if not hasattr(_ct, "_RemainderColsList"):

        class _RemainderColsList(collections.UserList):
            """Behaviour-compatible stand-in for scikit-learn 1.6's class."""

            def __init__(
                self,
                columns,
                *,
                future_dtype=None,
                warning_was_emitted=False,
                warning_enabled=True,
            ):
                super().__init__(columns)
                self.future_dtype = future_dtype
                self.warning_was_emitted = warning_was_emitted
                self.warning_enabled = warning_enabled

            def __getitem__(self, index):
                return super().__getitem__(index)

            def _show_remainder_cols_warning(self):
                return None

            def _repr_pretty_(self, printer, *_):
                printer.text(repr(self.data))

        _ct._RemainderColsList = _RemainderColsList
except Exception:  # pragma: no cover
    pass

import joblib
import pandas as pd
import streamlit as st

from utils.config import (
    DEFAULT_INPUT_VALUES,
    DEFAULT_MODEL_KEY,
    FEATURE_ORDER,
    MODEL_ORDER,
    MODEL_SPECS,
    SAVED_MODEL_SEARCH_ROOTS,
)
from utils.validation import build_patient_record

LOGGER = logging.getLogger(__name__)

_SUPPORTED_SUFFIXES = {".joblib", ".pkl", ".pickle"}


@dataclass
class LoadedModel:
    key: str
    display: str
    path: Path
    model: Any
    spec: dict[str, Any]
    feature_names: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def metrics(self) -> dict[str, float]:
        return self.spec.get("test", {})

    @property
    def train_metrics(self) -> dict[str, float]:
        return self.spec.get("train", {})

    @property
    def confusion_matrix(self) -> list[list[int]]:
        return self.spec.get("confusion_matrix", [[0, 0], [0, 0]])

    @property
    def rank_pr_auc(self) -> int:
        return int(self.spec.get("rank_pr_auc", 99))


@dataclass
class ModelRegistry:
    available: dict[str, LoadedModel] = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)
    discovered_paths: dict[str, list[Path]] = field(default_factory=dict)
    canonical_root: Path | None = None
    load_warnings: list[str] = field(default_factory=list)

    @property
    def available_keys(self) -> list[str]:
        return [key for key in MODEL_ORDER if key in self.available]

    @property
    def all_keys(self) -> list[str]:
        return list(MODEL_ORDER)

    @property
    def default_key(self) -> str | None:
        if DEFAULT_MODEL_KEY in self.available:
            return DEFAULT_MODEL_KEY
        if not self.available:
            return None
        return min(
            self.available,
            key=lambda key: (self.available[key].rank_pr_auc, key),
        )

    def get(self, key: str) -> LoadedModel | None:
        return self.available.get(key)

    @property
    def schema_consistent(self) -> bool:
        return all(
            loaded.feature_names == FEATURE_ORDER for loaded in self.available.values()
        )


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    for root in SAVED_MODEL_SEARCH_ROOTS:
        if root.exists() and root.is_dir():
            roots.append(root)
    return roots


def _normalise_stem(stem: str) -> str:
    value = stem.lower().replace(" ", "_").replace("-", "_")
    for suffix in ("_model", "_pipeline", "_classifier"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    return value


def _match_model_key(stem: str) -> str | None:
    if stem in MODEL_SPECS:
        return stem
    normalised = _normalise_stem(stem)
    for key in MODEL_SPECS:
        if _normalise_stem(key) == normalised:
            return key
    return None


def _path_rank(path: Path) -> tuple[int, int, str]:
    """Prefer one canonical copy when the archive contains mirrored folders."""
    parts = {part.lower() for part in path.parts}
    is_content_mirror = "content" in parts
    return (1 if is_content_mirror else 0, len(path.parts), str(path).lower())


def discover_model_files() -> tuple[dict[str, list[Path]], list[Path]]:
    candidates: dict[str, list[Path]] = {key: [] for key in MODEL_SPECS}
    roots = _candidate_roots()
    for root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in _SUPPORTED_SUFFIXES:
                continue
            key = _match_model_key(path.stem)
            if key is not None:
                candidates[key].append(path)
    return {key: sorted(paths, key=_path_rank) for key, paths in candidates.items()}, roots


def _validate_loaded_model(model: Any) -> tuple[list[str], list[str]]:
    warnings_found: list[str] = []
    errors: list[str] = []

    for method in ("predict", "predict_proba"):
        if not hasattr(model, method):
            errors.append(f"Saved artifact does not implement {method}().")

    feature_names = list(getattr(model, "feature_names_in_", []))
    if feature_names:
        if feature_names != FEATURE_ORDER:
            if set(feature_names) == set(FEATURE_ORDER):
                warnings_found.append(
                    "Feature names match but column order differs from the "
                    "application schema; inputs are reordered before inference."
                )
            else:
                missing = sorted(set(FEATURE_ORDER) - set(feature_names))
                extra = sorted(set(feature_names) - set(FEATURE_ORDER))
                errors.append(
                    "Feature schema mismatch. "
                    f"Missing: {missing or 'none'}; unexpected: {extra or 'none'}."
                )
    else:
        warnings_found.append(
            "Pipeline does not expose feature_names_in_; a smoke prediction "
            "was used to verify the 29-column input contract."
        )

    classes = list(getattr(model, "classes_", []))
    if classes and classes != [0, 1]:
        errors.append(f"Unexpected target classes: {classes}. Expected [0, 1].")

    if not errors:
        try:
            record = build_patient_record(DEFAULT_INPUT_VALUES)
            probe = pd.DataFrame([record], columns=FEATURE_ORDER)
            probability = model.predict_proba(probe)
            if probability.ndim != 2 or probability.shape[1] != 2:
                errors.append(
                    "predict_proba() did not return a two-column probability matrix."
                )
            prediction = model.predict(probe)
            if len(prediction) != 1:
                errors.append("predict() did not return exactly one prediction.")
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI
            errors.append(f"Smoke prediction failed: {type(exc).__name__}: {exc}")

    return warnings_found, errors


def load_registry() -> ModelRegistry:
    """Discover and load every compatible saved model.

    A model that fails to load is reported in ``unavailable`` and is never
    silently substituted with another model.
    """
    registry = ModelRegistry()
    candidates, roots = discover_model_files()
    registry.canonical_root = roots[0] if roots else None
    registry.discovered_paths = candidates

    if not roots:
        registry.load_warnings.append(
            "No saved_models directory was found. Expected "
            "ml_models/saved_models under the project root."
        )
        return registry

    for key, paths in candidates.items():
        if not paths:
            registry.unavailable[key] = (
                "No matching artifact was found under ml_models/saved_models."
            )
            continue

        path = paths[0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = joblib.load(path)
            model_warnings, errors = _validate_loaded_model(model)
            if errors:
                registry.unavailable[key] = "; ".join(errors)
                continue
            spec = MODEL_SPECS[key]
            loaded = LoadedModel(
                key=key,
                display=spec["display"],
                path=path,
                model=model,
                spec=spec,
                feature_names=list(getattr(model, "feature_names_in_", FEATURE_ORDER)),
                warnings=model_warnings,
            )
            registry.available[key] = loaded
            registry.load_warnings.extend(
                f"{spec['display']}: {warning}" for warning in model_warnings
            )
            if len(paths) > 1:
                LOGGER.info(
                    "%s has %d copies; using %s", key, len(paths), path
                )
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI
            registry.unavailable[key] = (
                f"{type(exc).__name__}: {exc}"
            )
            LOGGER.exception("Could not load saved model %s", path)

    return registry


@st.cache_resource(show_spinner=False)
def get_model_registry() -> ModelRegistry:
    """Streamlit-cached registry: models load once per process, not per rerun."""
    return load_registry()


def get_available_models() -> list[LoadedModel]:
    registry = get_model_registry()
    return [registry.available[key] for key in registry.available_keys]


def get_default_model_key() -> str | None:
    return get_model_registry().default_key


def clear_model_cache() -> None:
    get_model_registry.clear()
