"""Prediction and per-patient explanation services.

The saved pipelines are used exactly as trained.  No scaler, encoder,
resampler, or model is re-fitted here.  The only transformation performed by
this module is the deterministic re-creation of the two derived columns that
the preprocessing notebook added (``bmi_category`` and ``average_glucose``).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from services.model_loader import LoadedModel, get_model_registry
from utils.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURE_ORDER,
    FIELD_LABELS,
    FIELD_SHORT,
)
from utils.validation import build_patient_record

DECISION_THRESHOLD = 0.5

# Explanation configuration.  The background is a deterministic sample of the
# original preprocessed dataset, transformed by each model's saved
# preprocessor.  It is never resampled and no scaler/encoder is re-fitted.
_SHAP_BACKGROUND_ROWS = 40
_KERNEL_BACKGROUND_ROWS = 20
_KERNEL_NSAMPLES = 150
_SHAP_SEED = 42
_ADDITIVITY_TOLERANCE = 5e-3
_EXPLANATION_LOCK = threading.Lock()

_TREE_RAW_TYPES = {"XGBClassifier"}
_TREE_PROBABILITY_TYPES = {
    "RandomForestClassifier",
    "DecisionTreeClassifier",
    "ExtraTreesClassifier",
    "GradientBoostingClassifier",
}
_LINEAR_TYPES = {
    "LogisticRegression",
    "LogisticRegressionCV",
    "RidgeClassifier",
    "RidgeClassifierCV",
    "SGDClassifier",
    "PassiveAggressiveClassifier",
    "Perceptron",
}


@dataclass
class PredictionResult:
    model_key: str
    model_display: str
    label: str
    class_index: int
    positive_probability: float
    negative_probability: float
    threshold: float
    record: dict[str, Any]
    feature_frame: pd.DataFrame = field(repr=False)
    supports_probability: bool = True

    @property
    def is_positive(self) -> bool:
        return self.class_index == 1

    @property
    def confidence(self) -> float:
        """Distance from the 0.5 decision boundary, not a calibrated confidence."""
        return abs(self.positive_probability - self.threshold)


@dataclass
class FeatureContribution:
    feature: str
    label: str
    value: Any
    contribution: float

    @property
    def direction(self) -> str:
        return "increases" if self.contribution >= 0 else "decreases"


def build_feature_frame(values: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create the exact 29-column frame expected by every saved pipeline."""
    record = build_patient_record(values)
    frame = pd.DataFrame([record], columns=FEATURE_ORDER)
    return frame, record


def _probabilities(model: Any, frame: pd.DataFrame) -> tuple[float, float, int]:
    proba = model.predict_proba(frame)
    if proba.ndim != 2 or proba.shape[1] != 2:
        raise ValueError(
            "Selected model returned an unexpected probability shape: "
            f"{getattr(proba, 'shape', None)}."
        )
    classes = list(getattr(model, "classes_", [0, 1]))
    positive_index = classes.index(1) if 1 in classes else 1
    negative_index = classes.index(0) if 0 in classes else 0
    positive = float(proba[0, positive_index])
    negative = float(proba[0, negative_index])
    class_index = 1 if positive >= DECISION_THRESHOLD else 0
    return positive, negative, class_index


def predict_with_model(
    loaded_model: LoadedModel,
    values: dict[str, Any],
) -> PredictionResult:
    """Run one real inference call through the selected saved pipeline."""
    frame, record = build_feature_frame(values)
    positive, negative, class_index = _probabilities(loaded_model.model, frame)
    return PredictionResult(
        model_key=loaded_model.key,
        model_display=loaded_model.display,
        label="Yes" if class_index == 1 else "No",
        class_index=class_index,
        positive_probability=positive,
        negative_probability=negative,
        threshold=DECISION_THRESHOLD,
        record=record,
        feature_frame=frame,
    )


def _original_feature(transformed_name: str) -> str | None:
    name = str(transformed_name)
    if name.startswith("num__"):
        return name[5:]
    if name.startswith("cat__"):
        rest = name[5:]
        for categorical in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            if rest.startswith(categorical + "_"):
                return categorical
    return None


@dataclass
class _ExplainerBundle:
    """Cached explainer plus the metadata needed to read its output correctly."""

    explainer: Any = field(repr=False)
    feature_names: list[str]
    output_space: str
    explainer_name: str
    positive_index: int
    sign: float
    n_classes: int
    kind: str


def _positive_probability_function(estimator: Any, positive_index: int):
    """A one-output prediction function for model-agnostic explainers."""

    def function(data: Any) -> Any:
        array = np.asarray(data, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        return estimator.predict_proba(array)[:, positive_index]

    return function


@st.cache_data(show_spinner=False)
def _shap_background_frame() -> pd.DataFrame:
    """Deterministic, representative sample of the original processed rows."""
    frame = pd.read_csv(DATA_PATH, usecols=FEATURE_ORDER)
    return frame.sample(
        n=min(_SHAP_BACKGROUND_ROWS, len(frame)),
        random_state=_SHAP_SEED,
    ).reset_index(drop=True)


def _build_explainer_bundle(loaded: LoadedModel) -> _ExplainerBundle:
    import shap

    pipeline = loaded.model
    steps = getattr(pipeline, "named_steps", {})
    preprocessor = steps.get("preprocessor")
    estimator = steps.get("model")
    if preprocessor is None or estimator is None:
        raise ValueError(
            "Saved pipeline does not expose its preprocessing and model stages."
        )

    names = [str(name) for name in preprocessor.get_feature_names_out()]
    background = np.asarray(
        preprocessor.transform(_shap_background_frame()),
        dtype=float,
    )

    classes = list(getattr(pipeline, "classes_", getattr(estimator, "classes_", [])))
    if 1 not in classes:
        raise ValueError("Saved pipeline does not expose class 1 (Yes).")
    positive_index = classes.index(1)
    n_classes = len(classes)
    estimator_name = type(estimator).__name__

    if estimator_name in _TREE_RAW_TYPES:
        # XGBoost exposes interventional tree SHAP only in raw margin space;
        # probability-space interventional SHAP is not supported by its
        # categorical split representation.
        explainer = shap.TreeExplainer(
            estimator,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )
        output_space = "log-odds"
        explainer_name = "TreeExplainer · XGBoost raw margin"
        sign = 1.0 if positive_index == 1 else -1.0
        kind = "tree-raw"
    elif estimator_name in _TREE_PROBABILITY_TYPES:
        explainer = shap.TreeExplainer(
            estimator,
            data=background,
            feature_perturbation="interventional",
            model_output="probability",
        )
        output_space = "probability"
        explainer_name = "TreeExplainer · interventional probability"
        sign = 1.0
        kind = "tree-probability"
    elif estimator_name in _LINEAR_TYPES and hasattr(estimator, "coef_"):
        explainer = shap.LinearExplainer(
            estimator,
            masker=background,
            feature_names=names,
        )
        output_space = "log-odds"
        explainer_name = "LinearExplainer · decision function"
        # Binary coef_/intercept_ describe classes_[-1]; flip if class 1 is
        # stored in the first position instead of assuming an ordering.
        sign = 1.0 if positive_index == 1 else -1.0
        kind = "linear"
    else:
        # Real processed rows are used instead of k-means centroids: averaged
        # centroids can fall outside a calibrated SVM's decision region and
        # produce an unrepresentative (even all-zero) probability baseline.
        kernel_background = background[: min(_KERNEL_BACKGROUND_ROWS, len(background))]
        explainer = shap.KernelExplainer(
            _positive_probability_function(estimator, positive_index),
            kernel_background,
            feature_names=names,
        )
        output_space = "probability"
        explainer_name = "KernelExplainer · model-agnostic probability"
        sign = 1.0
        kind = "kernel"

    return _ExplainerBundle(
        explainer=explainer,
        feature_names=names,
        output_space=output_space,
        explainer_name=explainer_name,
        positive_index=positive_index,
        sign=sign,
        n_classes=n_classes,
        kind=kind,
    )


@st.cache_resource(show_spinner=False)
def _get_explainer_bundle(
    model_key: str,
) -> tuple[_ExplainerBundle | None, str | None]:
    registry = get_model_registry()
    loaded = registry.get(model_key)
    if loaded is None:
        return None, "The selected model is not available for explanation."
    try:
        return _build_explainer_bundle(loaded), None
    except Exception as exc:  # noqa: BLE001 - explanation is optional
        return None, (
            "SHAP explainer could not be prepared for this model: "
            f"{type(exc).__name__}: {exc}"
        )


def _first_row(array: Any, n_features: int) -> np.ndarray:
    values = np.asarray(array, dtype=float)
    if values.ndim == 1:
        return values
    if values.ndim == 2:
        return values[0]
    if values.size % n_features == 0:
        return values.reshape(-1, n_features)[0]
    return values.reshape(-1)


def _select_positive_row(values: Any, bundle: _ExplainerBundle) -> np.ndarray:
    n_features = len(bundle.feature_names)
    if isinstance(values, list):
        index = bundle.positive_index if len(values) > 1 else 0
        return _first_row(values[index], n_features)

    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        return array
    if array.ndim == 2:
        return array[0]
    if array.ndim == 3:
        # ``shap_values`` has historically returned (n, features, classes) and
        # some versions return (n, classes, features).  Both are handled.
        if array.shape[-1] == bundle.n_classes and array.shape[1] == n_features:
            return array[0, :, bundle.positive_index]
        if array.shape[1] == bundle.n_classes and array.shape[2] == n_features:
            return array[0, bundle.positive_index, :]
        if array.shape[0] == bundle.n_classes and array.shape[2] == n_features:
            return array[bundle.positive_index, 0, :]
    raise ValueError(f"Unexpected SHAP value shape: {array.shape}")


def _select_positive_base(values: Any, bundle: _ExplainerBundle) -> float:
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        return float(array)
    if array.ndim == 1:
        if array.size == 1:
            return float(array[0])
        if array.size == bundle.n_classes:
            return float(array[bundle.positive_index])
        return float(array[min(bundle.positive_index, array.size - 1)])
    if array.ndim == 2:
        if array.shape[-1] == bundle.n_classes:
            return float(array[0, bundle.positive_index])
        if array.shape[0] == bundle.n_classes:
            return float(array[bundle.positive_index, 0])
        if array.shape[0] == 1:
            return float(
                array[0, min(bundle.positive_index, array.shape[1] - 1)]
            )
    flat = array.reshape(-1)
    if flat.size > bundle.positive_index:
        return float(flat[bundle.positive_index])
    return float(flat[0])


def _logit(probability: float) -> float:
    clipped = min(max(float(probability), 1e-12), 1.0 - 1e-12)
    return float(np.log(clipped) - np.log1p(-clipped))


def _compute_shap(
    bundle: _ExplainerBundle,
    transformed: Any,
) -> tuple[np.ndarray, float]:
    if bundle.kind == "kernel":
        with _EXPLANATION_LOCK:
            state = np.random.get_state()
            try:
                np.random.seed(_SHAP_SEED)
                raw_values = bundle.explainer.shap_values(
                    transformed,
                    nsamples=_KERNEL_NSAMPLES,
                    l1_reg=0.0,
                )
            finally:
                np.random.set_state(state)
        base_raw = bundle.explainer.expected_value
    else:
        explanation = bundle.explainer(transformed)
        raw_values = getattr(explanation, "values", explanation)
        base_raw = getattr(
            explanation,
            "base_values",
            getattr(bundle.explainer, "expected_value", None),
        )
        if base_raw is None:
            raise ValueError("SHAP explainer did not return a base value.")

    row = _select_positive_row(raw_values, bundle)
    if row.size != len(bundle.feature_names):
        raise ValueError(
            f"SHAP returned {row.size} values for "
            f"{len(bundle.feature_names)} transformed features."
        )
    base = _select_positive_base(base_raw, bundle)
    return row * bundle.sign, base * bundle.sign


def _contribution_payload(item: FeatureContribution) -> dict[str, Any]:
    return {
        "feature": item.feature,
        "label": item.label,
        "value": item.value,
        "contribution": item.contribution,
        "direction": item.direction,
    }


def _select_display_contributions(
    positive: list[FeatureContribution],
    negative: list[FeatureContribution],
    top_n: int,
) -> list[FeatureContribution]:
    """Keep both directions visible instead of only the largest magnitudes."""
    limit = max(1, int(top_n))
    half = max(1, limit // 2)
    chosen = list(positive[:half])
    chosen.extend(negative[: limit - min(len(positive), half)])

    if len(chosen) < limit:
        chosen_features = {item.feature for item in chosen}
        remaining = [
            item
            for item in positive + negative
            if item.feature not in chosen_features
        ]
        remaining.sort(key=lambda item: abs(item.contribution), reverse=True)
        chosen.extend(remaining[: limit - len(chosen)])

    chosen.sort(key=lambda item: abs(item.contribution), reverse=True)
    return chosen


def explain_prediction(
    loaded_model: LoadedModel,
    values: dict[str, Any],
    top_n: int = 8,
) -> tuple[list[FeatureContribution] | None, str | None, dict[str, Any]]:
    """Return signed SHAP contributions for the selected saved model.

    The explainer follows the actual estimator type: tree SHAP for XGBoost,
    Random Forest and Decision Tree, LinearExplainer for Logistic Regression,
    and a validated model-agnostic KernelExplainer for RBF SVM and KNN.

    Returns ``(contributions, reason, extras)``.  When an explainer cannot be
    built, or its additivity check fails, ``contributions`` is None and
    ``reason`` explains why.  No explanation is fabricated or shown when the
    validation does not pass.
    """
    bundle, bundle_error = _get_explainer_bundle(loaded_model.key)
    if bundle is None or bundle_error:
        return (
            None,
            bundle_error or "SHAP explainer could not be prepared for this model.",
            {},
        )

    frame, record = build_feature_frame(values)
    steps = getattr(loaded_model.model, "named_steps", {})
    preprocessor = steps.get("preprocessor")
    estimator = steps.get("model")
    if preprocessor is None or estimator is None:
        return (
            None,
            "Saved pipeline does not expose its preprocessing and model stages.",
            {},
        )

    try:
        transformed = preprocessor.transform(frame)
        row, base_value = _compute_shap(bundle, transformed)

        probability = float(
            estimator.predict_proba(transformed)[0, bundle.positive_index]
        )
        target = (
            probability
            if bundle.output_space == "probability"
            else _logit(probability)
        )
        contribution_sum = float(np.sum(row))
        reconstruction = float(base_value + contribution_sum)
        additivity_error = abs(reconstruction - target)
        if not np.isfinite(additivity_error):
            raise ValueError("SHAP additivity check produced a non-finite error.")
        if additivity_error > _ADDITIVITY_TOLERANCE:
            return (
                None,
                "SHAP explanation failed its additivity check "
                f"(absolute error {additivity_error:.3g} in "
                f"{bundle.output_space} space). The explanation is withheld "
                "rather than showing a misleading result.",
                {},
            )

        aggregated: dict[str, float] = {}
        for name, value in zip(bundle.feature_names, row):
            original = _original_feature(name)
            if original is None:
                continue
            aggregated[original] = aggregated.get(original, 0.0) + float(value)

        contributions = [
            FeatureContribution(
                feature=feature,
                label=FIELD_LABELS.get(feature, feature),
                value=record.get(feature),
                contribution=value,
            )
            for feature, value in aggregated.items()
        ]
        contributions.sort(key=lambda item: abs(item.contribution), reverse=True)

        positive_sorted = sorted(
            (item for item in contributions if item.contribution > 0),
            key=lambda item: item.contribution,
            reverse=True,
        )
        negative_sorted = sorted(
            (item for item in contributions if item.contribution < 0),
            key=lambda item: item.contribution,
        )
        shown = _select_display_contributions(
            positive_sorted,
            negative_sorted,
            top_n,
        )
        all_zero = not positive_sorted and not negative_sorted
        if not shown and contributions:
            # A saturated probability can make every contribution zero at
            # machine precision.  The zero decomposition is still the correct
            # patient-specific explanation, so show it instead of claiming the
            # explainer is unavailable.
            shown = contributions[: max(1, int(top_n))]

        extras = {
            "explainer": bundle.explainer_name,
            "output_space": bundle.output_space,
            "base_value": base_value,
            "contribution_sum": contribution_sum,
            "reconstruction": reconstruction,
            "target_value": target,
            "model_probability": probability,
            "additivity_error": additivity_error,
            "all_zero": all_zero,
            "n_transformed_features": len(bundle.feature_names),
            "n_original_features": len(contributions),
            "n_positive_contributors": len(positive_sorted),
            "n_negative_contributors": len(negative_sorted),
            "top_positive": [
                _contribution_payload(item) for item in positive_sorted[:5]
            ],
            "top_negative": [
                _contribution_payload(item) for item in negative_sorted[:5]
            ],
        }
        return shown, None, extras
    except Exception as exc:  # noqa: BLE001 - optional explanation
        return (
            None,
            f"SHAP explanation could not be computed: {type(exc).__name__}: {exc}",
            {},
        )


def contribution_frame(result: PredictionResult) -> pd.DataFrame:
    """Compact, human-readable review of the record sent to the pipeline.

    Values are rendered as strings so the table is Arrow-safe even though the
    record mixes numeric and categorical fields.
    """
    rows = []
    for feature in FEATURE_ORDER:
        value = result.record.get(feature)
        if isinstance(value, float):
            value = f"{round(value, 4):g}"
        rows.append(
            {
                "Feature": FIELD_LABELS.get(feature, feature),
                "Value": str(value),
                "Short name": FIELD_SHORT.get(feature, feature),
            }
        )
    return pd.DataFrame(rows)
