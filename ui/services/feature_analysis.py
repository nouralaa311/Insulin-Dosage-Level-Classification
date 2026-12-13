"""Transparent feature and dataset analysis helpers.

Only descriptive, reproducible operations are performed here.  Nothing in
this module changes the original data, preprocessing, or saved models.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OrdinalEncoder

from utils.config import (
    CATEGORICAL_FEATURES,
    FEATURE_ORDER,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    TARGET_MAP,
)


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The 29-column feature frame used by the saved pipelines."""
    return df[FEATURE_ORDER].copy()


def model_target(df: pd.DataFrame) -> pd.Series:
    return df[TARGET_COLUMN].map(TARGET_MAP).astype(int)


def dataset_profile(df: pd.DataFrame) -> dict[str, Any]:
    target_counts = df[TARGET_COLUMN].value_counts(dropna=False).to_dict()
    numeric_summary: dict[str, dict[str, float]] = {}
    for column in NUMERIC_FEATURES:
        series = pd.to_numeric(df[column], errors="coerce")
        numeric_summary[column] = {
            "min": float(series.min()),
            "q1": float(series.quantile(0.25)),
            "median": float(series.median()),
            "q3": float(series.quantile(0.75)),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std()),
        }
    category_counts: dict[str, dict[str, int]] = {}
    for column in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        if column in df.columns:
            category_counts[column] = {
                str(key): int(value)
                for key, value in df[column].value_counts(dropna=False).items()
            }
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "feature_count": len(FEATURE_ORDER),
        "numeric_features": len(NUMERIC_FEATURES),
        "categorical_features": len(CATEGORICAL_FEATURES),
        "missing_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "target_rates": {
            str(k): float(v / len(df)) for k, v in target_counts.items()
        },
        "numeric_summary": numeric_summary,
        "category_counts": category_counts,
    }


def correlation_matrix(df: pd.DataFrame) -> tuple[list[str], list[list[float]]]:
    corr = df[NUMERIC_FEATURES].corr()
    return list(corr.columns), [[float(v) for v in row] for row in corr.values]


def target_correlation(df: pd.DataFrame) -> dict[str, float]:
    y = model_target(df)
    values = df[NUMERIC_FEATURES].corrwith(y)
    return {str(k): float(v) for k, v in values.items()}


def mutual_information(df: pd.DataFrame) -> dict[str, float]:
    encoded = df[FEATURE_ORDER].copy()
    categorical = [c for c in FEATURE_ORDER if encoded[c].dtype == object]
    if categorical:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        encoded[categorical] = encoder.fit_transform(encoded[categorical])
    scores = mutual_info_classif(
        encoded.to_numpy(dtype=float),
        model_target(df).to_numpy(),
        random_state=42,
        n_neighbors=5,
    )
    return {
        feature: float(score) for feature, score in zip(FEATURE_ORDER, scores)
    }


def high_correlation_pairs(
    df: pd.DataFrame, threshold: float = 0.7
) -> list[tuple[str, str, float]]:
    corr = df[NUMERIC_FEATURES].corr().abs()
    pairs: list[tuple[str, str, float]] = []
    for index, first in enumerate(corr.columns):
        for second in corr.columns[index + 1 :]:
            value = float(corr.loc[first, second])
            if value >= threshold:
                pairs.append((str(first), str(second), value))
    return sorted(pairs, key=lambda item: item[2], reverse=True)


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


def aggregate_transformed_importance(
    feature_names: list[str], values: np.ndarray
) -> dict[str, float]:
    aggregated: dict[str, float] = {}
    for name, value in zip(feature_names, values):
        original = _original_feature(name)
        if original is None:
            continue
        aggregated[original] = aggregated.get(original, 0.0) + float(value)
    return aggregated


def tree_importance(model: Any, preprocessor: Any) -> dict[str, float]:
    classifier = getattr(model, "named_steps", {}).get("model", model)
    importances = getattr(classifier, "feature_importances_", None)
    if importances is None:
        return {}
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    return aggregate_transformed_importance(names, np.asarray(importances))


def permutation_feature_importance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 5,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    result = permutation_importance(
        model,
        X,
        y,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="average_precision",
        n_jobs=1,
    )
    return {
        feature: {
            "mean": float(result.importances_mean[index]),
            "std": float(result.importances_std[index]),
        }
        for index, feature in enumerate(X.columns)
    }


def shap_global_importance(
    model: Any,
    X_sample: pd.DataFrame,
    max_rows: int = 400,
) -> tuple[dict[str, float], str | None]:
    try:
        import shap

        classifier = getattr(model, "named_steps", {}).get("model")
        preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
        if classifier is None or preprocessor is None:
            return {}, "Pipeline does not expose model/preprocessor steps."
        sample = X_sample.head(max_rows)
        transformed = preprocessor.transform(sample)
        names = [str(name) for name in preprocessor.get_feature_names_out()]
        explainer = shap.TreeExplainer(classifier)
        values = explainer.shap_values(transformed)
        if isinstance(values, list):
            values = values[1] if len(values) > 1 else values[0]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1]
        mean_abs = np.abs(values).mean(axis=0)
        aggregated = aggregate_transformed_importance(names, mean_abs)
        return aggregated, None
    except Exception as exc:  # noqa: BLE001 - optional explanation
        return {}, f"{type(exc).__name__}: {exc}"


def top_items(values: dict[str, float], n: int = 10) -> list[tuple[str, float]]:
    return sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)[:n]
