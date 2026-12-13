"""Project transparency, methodology and limitations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.layout import (
    disclaimer,
    metric_grid,
    page_intro,
    section_header,
)
from services.model_loader import ModelRegistry
from utils.config import (
    BASE_INPUT_FEATURES,
    DATASET_STATS,
    DERIVED_FEATURES,
    FEATURE_ORDER,
    FIELD_LABELS,
    METRIC_GLOSSARY,
    MODEL_ORDER,
    MODEL_SPECS,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
)
from utils.helpers import metric, pct


def _artifact_label(path) -> str:
    """Render an artifact path relative to the project root when possible."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _artifacts_table(registry: ModelRegistry) -> pd.DataFrame:
    rows = []
    for key in MODEL_ORDER:
        spec = MODEL_SPECS[key]
        loaded = registry.available.get(key)
        paths = registry.discovered_paths.get(key, [])
        rows.append(
            {
                "Model": spec["display"],
                "Status": "Loaded & schema-validated" if loaded else "Unavailable",
                "Test PR-AUC": spec["test"]["pr_auc"],
                "Test ROC-AUC": spec["test"]["roc_auc"],
                "Artifact": _artifact_label(loaded.path)
                if loaded
                else (str(paths[0]) if paths else "not found"),
                "Copies found": len(paths),
            }
        )
    return pd.DataFrame(rows)


def render_about(registry: ModelRegistry, selected_key: str | None) -> None:
    page_intro(
        "Transparency",
        "About this project",
        "Verified project facts, the exact model loading strategy, the feature "
        "schema, evaluation methodology, metric definitions and the limits of this "
        "research application.",
    )
    best = MODEL_SPECS["tuned_xgboost_model"]
    best_gap = best["train"]["pr_auc"] - best["test"]["pr_auc"]
    metric_grid(
        [
            {
                "label": "Task",
                "value": "Binary",
                "sub": "Predict insulin_use: Yes / No. Not dosage prediction.",
                "tone": "cyan",
            },
            {
                "label": "Best PR-AUC",
                "value": metric(best["test"]["pr_auc"]),
                "sub": "Tuned XGBoost · verified hold-out result.",
                "tone": "blue",
            },
            {
                "label": "Default engine",
                "value": "XGB",
                "sub": "Chosen on PR-AUC and train-test gap, not accuracy.",
                "tone": "violet",
            },
            {
                "label": "Schema",
                "value": "29",
                "sub": "27 user inputs + 2 deterministic derived features.",
                "tone": "good",
            },
        ]
    )

    section_header(
        "Objective",
        "What the system does — and does not do",
        None,
    )
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            **Objective.** Classify whether a patient record belongs to the
            insulin-use class (`Yes`) or the non-use class (`No`) using the six
            original saved machine-learning pipelines.

            **This is not a dosage system.** The application never calculates,
            recommends, adjusts or prescribes insulin. It does not provide treatment
            advice. It is a research and educational interface around a binary
            classifier.
            """
        )
    with right:
        st.markdown(
            """
            **Source of truth.** The original notebooks, the preprocessed CSV and the
            joblib artifacts in `ml_models/saved_models/` are read-only. The UI does
            not retrain, overwrite, move or replace any model, and it does not alter
            the dataset or evaluation results.

            **Inference.** Every prediction is produced by the saved pipeline selected
            in the sidebar. Preprocessing/scaling/encoding steps embedded in those
            pipelines are preserved.
            """
        )

    section_header("Dataset", "Preprocessed modelling table")
    st.markdown(
        f"""
        - **Rows:** {DATASET_STATS['rows']:,} after preprocessing
          ({DATASET_STATS['raw_rows']:,} raw rows in the supplied raw CSV).
        - **Target:** `insulin_use` with classes `No` ({DATASET_STATS['negative_rows']:,})
          and `Yes` ({DATASET_STATS['positive_rows']:,}), a positive rate of
          **{pct(DATASET_STATS['positive_rate'], 2)}**.
        - **Model features:** {DATASET_STATS['features']} after removing the target and
          the constant `diabetes_complication_count` column.
        - **Missing values:** {DATASET_STATS['missing_values']:,}; **duplicate rows:**
          {DATASET_STATS['duplicate_rows']:,} in the preprocessed table.
        - **Hold-out split reproduced for verification:** {DATASET_STATS['train_rows']:,}
          train / {DATASET_STATS['test_rows']:,} test rows, stratified,
          `random_state=42`.
        """
    )

    section_header(
        "Workflow",
        "From raw data to a transparent UI",
    )
    st.markdown(
        """
        1. **Preprocessing notebook:** duplicate and missing-value checks, outlier
           removal, BMI-category creation, average-glucose creation and target checks.
        2. **Model notebook:** target encoding (`No`→0, `Yes`→1), removal of the
           constant complication-count column, stratified 80/20 split, median/most-
           frequent imputation, standardization of numeric features, one-hot encoding
           of categorical features, random oversampling inside each training pipeline,
           baseline model training, randomized hyperparameter search for XGBoost and
           Random Forest, and train/test evaluation.
        3. **Artifacts:** six complete `imblearn`/scikit-learn pipelines saved with
           joblib. Each pipeline includes its preprocessing, sampler step and fitted
           estimator.
        4. **UI:** discovers the artifacts, validates their 29-column schema, loads
           the selected pipeline, runs real inference, and presents verified metrics,
           reproduced curves, feature analysis and per-patient SHAP explanations for
           every saved model.
        """
    )

    section_header(
        "Saved model artifacts",
        "Discovery and validation report",
        "The project stores mirrored copies under trained_models/models and "
        "trained_models/content/models. The loader prefers one canonical copy per "
        "model and validates every artifact before exposing it.",
    )
    artifacts = _artifacts_table(registry)
    st.dataframe(
        artifacts.style.format({"Test PR-AUC": "{:.4f}", "Test ROC-AUC": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )
    loaded_count = len(registry.available)
    st.caption(
        f"{loaded_count} of 6 models loaded and passed schema validation. "
        "A model that fails validation is never silently replaced by another model; "
        "it is excluded from the selector and reported below."
    )
    if registry.unavailable:
        with st.expander("Unavailable model details", expanded=True):
            for key, reason in registry.unavailable.items():
                st.error(
                    f"**{MODEL_SPECS.get(key, {}).get('display', key)}** — {reason}",
                    icon="⚠️",
                )
    if registry.load_warnings:
        with st.expander("Loader warnings", expanded=False):
            for warning in registry.load_warnings:
                st.caption(f"• {warning}")

    with st.expander("Why a compatibility shim is used", expanded=False):
        st.markdown(
            """
            The joblib files were produced with **scikit-learn 1.6.1**. Their
            `ColumnTransformer` objects reference the private helper
            `_RemainderColsList`, which is absent from newer scikit-learn releases.
            The loader registers a behaviour-compatible stand-in before unpickling,
            so the original files load unchanged. No file is rewritten, and no
            preprocessing step is re-fitted. This is a loading compatibility measure,
            not a change to the original ML pipeline.
            """
        )

    section_header(
        "Best model & default",
        "Tuned XGBoost is the default inference engine",
    )
    st.markdown(
        f"""
        The default is **Tuned XGBoost**, based on the verified hold-out results:

        - Test **PR-AUC {best['test']['pr_auc']:.4f}** — highest of the six models.
        - Test **ROC-AUC {best['test']['roc_auc']:.4f}** — highest of the six models.
        - Test recall **{best['test']['recall']:.4f}**, precision
          **{best['test']['precision']:.4f}** at the default 0.5 threshold.
        - Train→test PR-AUC gap **{best_gap:.4f}** — much smaller than KNN (0.9332),
          Random Forest (0.7478) or SVM (0.6893).

        Accuracy alone would select SVM (0.9338), but its PR-AUC is only 0.1713.
        The default is therefore chosen on the imbalance-appropriate metric and
        overfitting behavior, not on accuracy.
        """
    )

    section_header(
        "Feature selection",
        "All 29 saved-pipeline features are required",
        "The investigation did not reduce the model input schema.",
    )
    st.markdown(
        f"""
        - The saved pipelines were trained on the full 29-feature schema. Dropping
          columns at inference time would break that contract or silently impute
          information, so **no feature is removed**.
        - The form requests the **{len(BASE_INPUT_FEATURES)} raw inputs** and
          derives **{', '.join(DERIVED_FEATURES)}** deterministically:
          BMI category from BMI (the notebook's thresholds) and average glucose from
          the four glucose measurements.
        - Verified signals include a dominant treatment-context association
          (`diabetes_medication`), glucose/resistance variables, and a large
          multicollinearity cluster around average glucose. A reduced-input model
          would need separate training and validation; the UI does not claim that a
          shorter form is equivalent to the original artifacts.
        """
    )
    with st.expander(f"Exact 29-column model schema ({len(FEATURE_ORDER)} features)"):
        schema_rows = []
        for index, name in enumerate(FEATURE_ORDER, start=1):
            kind = "numeric" if name in NUMERIC_FEATURES else "categorical"
            source = "derived" if name in DERIVED_FEATURES else "user input"
            schema_rows.append(
                {
                    "#": index,
                    "Column": name,
                    "Label": FIELD_LABELS.get(name, name),
                    "Type": kind,
                    "Source": source,
                }
            )
        st.dataframe(
            pd.DataFrame(schema_rows),
            width="stretch",
            hide_index=True,
            height=520,
        )

    section_header(
        "Metric glossary",
        "Why accuracy is not the headline",
        "Definitions in the context of this severely imbalanced binary target.",
    )
    for name, definition in METRIC_GLOSSARY.items():
        with st.expander(name):
            st.markdown(definition)

    section_header(
        "Limitations",
        "What this application cannot support",
    )
    st.markdown(
        """
        - The dataset has **severe class imbalance** (428 positives). PR-AUC values
          around 0.29 and precision around 0.24 at the 0.5 threshold are modest.
        - The data appear synthetic or research-oriented; clinical validity is not
          established. No external validation, calibration study or prospective
          evaluation is available.
        - `diabetes_medication` has an extremely strong association with the target
          and dominates several models. This may reflect the data-generation process
          rather than a transportable clinical signal.
        - The 0.5 decision threshold is the pipeline default, not a clinically
          optimized operating point. No cost-sensitive threshold analysis was part of
          the original evaluation.
        - Some models are severely overfit (KNN, Random Forest, SVM). Their training
          scores must not be read as generalization performance.
        - Per-patient SHAP explanations follow each artifact's architecture:
          TreeExplainer for XGBoost, Random Forest and Decision Tree,
          LinearExplainer for Logistic Regression, and a validated model-agnostic
          KernelExplainer for RBF SVM and KNN. The UI reports the explanation's
          output space (probability or log-odds) and withholds the explanation if
          its additivity check fails.
        - The system does **not** calculate insulin dosage, recommend insulin, or
          replace professional medical assessment.
        """
    )

    section_header("Technologies", "Stack")
    st.markdown(
        """
        Python · Streamlit · pandas · NumPy · scikit-learn · imbalanced-learn ·
        XGBoost · joblib · Plotly · SHAP · Pillow · custom CSS design system.
        """
    )
    if selected_key:
        st.caption(
            f"Currently selected inference model: "
            f"**{MODEL_SPECS[selected_key]['display']}**. This selection is controlled "
            "from the sidebar and does not change the project's best-model ranking."
        )
    disclaimer()
