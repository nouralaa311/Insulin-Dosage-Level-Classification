"""Dataset, model-evaluation and precomputed analytics services."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from services.feature_analysis import (
    correlation_matrix,
    dataset_profile,
    high_correlation_pairs,
    mutual_information,
    permutation_feature_importance,
    shap_global_importance,
    target_correlation,
    tree_importance,
)
from services.model_loader import ModelRegistry, load_registry
from utils.config import (
    ANALYTICS_BUNDLE_PATH,
    DATA_PATH,
    FEATURE_ORDER,
    MODEL_ORDER,
    MODEL_SPECS,
    PROJECT_ROOT,
    TARGET_COLUMN,
    TARGET_MAP,
)

_TREE_MODELS = [
    "tuned_xgboost_model",
    "tuned_random_forest_model",
    "decision_tree_model",
]


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessed dataset not found at {DATA_PATH}. "
            "The UI reads the original project artifact in place."
        )
    return pd.read_csv(DATA_PATH)


def reconstruct_split(
    df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Reproduce the notebook's exact 80/20 stratified hold-out split."""
    if df is None:
        df = load_dataset()
    data = df.dropna(subset=[TARGET_COLUMN]).copy()
    y = data[TARGET_COLUMN].map(TARGET_MAP).astype(int)
    X = data.drop(columns=[TARGET_COLUMN])
    constant_columns = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    X = X.drop(columns=constant_columns)
    X = X[FEATURE_ORDER]
    return train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )


def _downsample(values: np.ndarray, max_points: int = 350) -> list[float]:
    values = np.asarray(values)
    if values.size <= max_points:
        return [float(v) for v in values]
    indices = np.linspace(0, values.size - 1, max_points).astype(int)
    return [float(v) for v in values[indices]]


def compute_curves(
    registry: ModelRegistry | None = None,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
) -> dict[str, Any]:
    if registry is None:
        registry = load_registry()
    if X_test is None or y_test is None:
        _, X_test, _, y_test = reconstruct_split()

    curves: dict[str, Any] = {}
    for key in registry.available_keys:
        loaded = registry.available[key]
        try:
            probabilities = loaded.model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, probabilities)
            precision, recall, _ = precision_recall_curve(y_test, probabilities)
            curves[key] = {
                "roc": {
                    "fpr": _downsample(fpr),
                    "tpr": _downsample(tpr),
                    "auc": float(roc_auc_score(y_test, probabilities)),
                },
                "pr": {
                    "precision": _downsample(precision),
                    "recall": _downsample(recall),
                    "ap": float(average_precision_score(y_test, probabilities)),
                },
            }
        except Exception as exc:  # noqa: BLE001
            curves[key] = {"error": f"{type(exc).__name__}: {exc}"}
    return curves


def _relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def build_analytics_bundle(
    df: pd.DataFrame | None = None,
    registry: ModelRegistry | None = None,
) -> dict[str, Any]:
    """Compute the complete analytics bundle from the original artifacts.

    This is intentionally explicit: every curve and importance value is
    reproduced from the saved pipelines and the exact notebook hold-out split.
    """
    if df is None:
        df = pd.read_csv(DATA_PATH)
    if registry is None:
        registry = load_registry()

    profile = dataset_profile(df)
    _, X_test, _, y_test = reconstruct_split(df)
    curves = compute_curves(registry, X_test, y_test)

    tree_scores: dict[str, Any] = {}
    permutation_scores: dict[str, Any] = {}
    for key in _TREE_MODELS:
        loaded = registry.available.get(key)
        if loaded is None:
            continue
        preprocessor = getattr(loaded.model, "named_steps", {}).get("preprocessor")
        if preprocessor is not None:
            tree_scores[key] = tree_importance(loaded.model, preprocessor)
        if key in {"tuned_xgboost_model", "tuned_random_forest_model"}:
            permutation_scores[key] = permutation_feature_importance(
                loaded.model,
                X_test,
                y_test,
                n_repeats=5,
                random_state=42,
            )

    shap_values: dict[str, float] = {}
    shap_source = "tuned_xgboost_model"
    shap_error: str | None = None
    if shap_source in registry.available:
        sample = X_test.sample(
            n=min(400, len(X_test)), random_state=42
        ).reset_index(drop=True)
        shap_values, shap_error = shap_global_importance(
            registry.available[shap_source].model, sample, max_rows=400
        )

    columns, matrix = correlation_matrix(df)
    bundle = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": profile,
        "curves": curves,
        "target_correlation": target_correlation(df),
        "mutual_information": mutual_information(df),
        "correlation": {"columns": columns, "values": matrix},
        "high_correlation_pairs": [
            [first, second, float(value)]
            for first, second, value in high_correlation_pairs(df)
        ],
        "tree_importance": tree_scores,
        "permutation_importance": permutation_scores,
        "shap_global": shap_values,
        "shap_source_model": shap_source,
        "shap_error": shap_error,
        "model_paths": {
            key: _relative_path(loaded.path)
            for key, loaded in registry.available.items()
        },
        "unavailable": registry.unavailable,
        "model_metrics": {
            key: {
                "test": spec["test"],
                "train": spec["train"],
                "confusion_matrix": spec["confusion_matrix"],
            }
            for key, spec in MODEL_SPECS.items()
        },
    }
    return bundle


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def save_analytics_bundle(bundle: dict[str, Any], path: Path | None = None) -> Path:
    target = Path(path or ANALYTICS_BUNDLE_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(_json_safe(bundle), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


@st.cache_data(show_spinner=False)
def get_analytics_bundle() -> dict[str, Any]:
    if ANALYTICS_BUNDLE_PATH.exists():
        try:
            return json.loads(ANALYTICS_BUNDLE_PATH.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - fall back to a live computation
            pass
    return build_analytics_bundle()


def model_metrics_frame() -> pd.DataFrame:
    rows = []
    for key in MODEL_ORDER:
        spec = MODEL_SPECS[key]
        test = spec["test"]
        train = spec["train"]
        rows.append(
            {
                "model_key": key,
                "Model": spec["display"],
                "Test PR-AUC": test["pr_auc"],
                "Test ROC-AUC": test["roc_auc"],
                "Test F1": test["f1"],
                "Test F2": test["f2"],
                "Test Precision": test["precision"],
                "Test Recall": test["recall"],
                "Test Accuracy": test["accuracy"],
                "Train PR-AUC": train["pr_auc"],
                "Train ROC-AUC": train["roc_auc"],
                "PR-AUC Gap": train["pr_auc"] - test["pr_auc"],
                "PR-AUC Rank": spec["rank_pr_auc"],
            }
        )
    return pd.DataFrame(rows)


def dataset_class_distribution(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = load_dataset()
    counts = df[TARGET_COLUMN].value_counts().reindex(["No", "Yes"]).fillna(0)
    return pd.DataFrame(
        {
            "Class": ["No insulin use", "Insulin use"],
            "Count": [int(counts["No"]), int(counts["Yes"])],
            "Share": [
                float(counts["No"] / counts.sum()),
                float(counts["Yes"] / counts.sum()),
            ],
        }
    )


def feature_numeric_summary(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = load_dataset()
    numeric = df.select_dtypes(include="number")
    summary = numeric.describe().T.reset_index().rename(columns={"index": "Feature"})
    return summary
