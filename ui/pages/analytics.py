"""Advanced model and data analytics with Plotly."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.cards import metric_tiles
from components.charts import (
    PLOTLY_CONFIG,
    categorical_distribution,
    category_positive_rates,
    class_donut,
    confusion_heatmap,
    correlation_heatmap,
    gap_chart,
    importance_bar,
    model_metric_comparison,
    numeric_distribution,
    pr_curves,
    roc_curves,
    train_test_comparison,
)
from components.layout import (
    disclaimer,
    metric_grid,
    page_intro,
    section_header,
)
from services.analytics_service import (
    dataset_class_distribution,
    get_analytics_bundle,
    load_dataset,
    model_metrics_frame,
)
from services.model_loader import ModelRegistry
from utils.config import (
    CATEGORICAL_FEATURES,
    DATASET_STATS,
    FEATURE_ORDER,
    FIELD_LABELS,
    FIELD_SHORT,
    MODEL_SPECS,
    NUMERIC_FEATURES,
)
from utils.helpers import metric


def _highlight_selected_table(metrics_df: pd.DataFrame, selected_key: str | None) -> pd.io.formats.style.Styler:
    display = metrics_df.drop(columns=["model_key"]).copy()
    display = display.rename(columns={"PR-AUC Rank": "Rank"})
    numeric_columns = [c for c in display.columns if c not in {"Model", "Rank"}]
    styler = display.style.format({column: "{:.4f}" for column in numeric_columns})
    if selected_key:
        selected_name = MODEL_SPECS[selected_key]["display"]
        styler = styler.apply(
            lambda row: [
                "background-color: rgba(0,217,255,0.10); color:#EAF4FF;"
                if row["Model"] == selected_name
                else ""
                for _ in row
            ],
            axis=1,
        )
    return styler


def _leaderboard(metrics_df: pd.DataFrame, selected_key: str | None) -> None:
    metric_options = [
        "Test PR-AUC",
        "Test ROC-AUC",
        "Test F1",
        "Test F2",
        "Test Precision",
        "Test Recall",
        "Test Accuracy",
    ]
    chosen = st.selectbox(
        "Leaderboard metric",
        metric_options,
        index=0,
        key="analytics_metric",
        help="PR-AUC is the recommended primary metric for this imbalanced target.",
    )
    st.plotly_chart(
        model_metric_comparison(metrics_df, chosen, highlight_key=selected_key),
        use_container_width=True,
        config=PLOTLY_CONFIG,
    )
    st.dataframe(
        _highlight_selected_table(metrics_df, selected_key),
        width="stretch",
        hide_index=True,
        height=245,
    )
    st.download_button(
        "Download verified metrics CSV",
        metrics_df.drop(columns=["model_key"]).to_csv(index=False).encode("utf-8"),
        file_name="verified_model_metrics.csv",
        mime="text/csv",
        icon="⬇️",
    )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            train_test_comparison(metrics_df, "PR-AUC"),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
    with right:
        st.plotly_chart(
            gap_chart(metrics_df, highlight_key=selected_key),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
    st.caption(
        "Train/test values are the verified notebook hold-out results, independently "
        "reproduced from the saved pipelines on the exact stratified split "
        "(random_state=42, 20% test)."
    )


def _curves_and_matrices(
    bundle: dict, registry: ModelRegistry, selected_key: str | None
) -> None:
    curves = bundle.get("curves", {})
    if not curves:
        st.info("No reproduced curve data is available.", icon="ℹ️")
        return

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            roc_curves(curves, selected_key),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
    with right:
        st.plotly_chart(
            pr_curves(curves, selected_key),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
    st.caption(
        "Curves are recomputed from the saved pipelines on the reconstructed "
        "20% hold-out set. The selected model is drawn with a solid, thicker line."
    )

    if selected_key:
        loaded = registry.get(selected_key)
        if loaded:
            left, right = st.columns([0.9, 1.1])
            with left:
                st.plotly_chart(
                    confusion_heatmap(loaded.confusion_matrix, loaded.display),
                    use_container_width=True,
                    config=PLOTLY_CONFIG,
                )
            with right:
                st.markdown(f"### {loaded.display}")
                st.caption(loaded.spec.get("notes", ""))
                rows = []
                for split, values in (("Train", loaded.train_metrics), ("Test", loaded.metrics)):
                    rows.append(
                        {
                            "Split": split,
                            "PR-AUC": values.get("pr_auc"),
                            "ROC-AUC": values.get("roc_auc"),
                            "Precision": values.get("precision"),
                            "Recall": values.get("recall"),
                            "F1": values.get("f1"),
                            "F2": values.get("f2"),
                            "Accuracy": values.get("accuracy"),
                        }
                    )
                table = pd.DataFrame(rows)
                st.dataframe(
                    table.style.format(
                        {column: "{:.4f}" for column in table.columns if column != "Split"}
                    ),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    f"PR-AUC gap: "
                    f"{loaded.train_metrics.get('pr_auc', 0) - loaded.metrics.get('pr_auc', 0):.4f}. "
                    "A large gap is evidence of overfitting, not a reason to "
                    "re-train or alter the saved artifact."
                )


def _feature_signal(bundle: dict, selected_key: str | None) -> None:
    options: dict[str, tuple[str, dict[str, float], str]] = {}
    tree = bundle.get("tree_importance", {})
    perm = bundle.get("permutation_importance", {})
    mi = bundle.get("mutual_information", {})
    corr = bundle.get("target_correlation", {})
    shap_values = bundle.get("shap_global", {})

    if tree.get("tuned_xgboost_model"):
        options["Tuned XGBoost · tree gain"] = (
            "XGBoost gain importance is dominated by treatment context.",
            tree["tuned_xgboost_model"],
            MODEL_SPECS["tuned_xgboost_model"]["color"],
        )
    if tree.get("tuned_random_forest_model"):
        options["Tuned Random Forest · tree importance"] = (
            "Random-forest impurity importance, aggregated to original columns.",
            tree["tuned_random_forest_model"],
            MODEL_SPECS["tuned_random_forest_model"]["color"],
        )
    if perm.get("tuned_xgboost_model"):
        options["Tuned XGBoost · permutation (PR-AUC)"] = (
            "Drop in hold-out PR-AUC when a feature is shuffled.",
            {name: value["mean"] for name, value in perm["tuned_xgboost_model"].items()},
            MODEL_SPECS["tuned_xgboost_model"]["color"],
        )
    if perm.get("tuned_random_forest_model"):
        options["Tuned Random Forest · permutation (PR-AUC)"] = (
            "Drop in hold-out PR-AUC when a feature is shuffled.",
            {name: value["mean"] for name, value in perm["tuned_random_forest_model"].items()},
            MODEL_SPECS["tuned_random_forest_model"]["color"],
        )
    if mi:
        options["Mutual information"] = (
            "Univariate dependence with the target, including non-linear signal.",
            mi,
            "#9C7BFF",
        )
    if corr:
        options["Correlation with target"] = (
            "Point-biserial Pearson correlation; modest values are expected here.",
            corr,
            "#FBBF24",
        )
    if shap_values:
        options["Global SHAP · Tuned XGBoost"] = (
            "Mean absolute SHAP value across hold-out rows.",
            shap_values,
            "#34D399",
        )

    if not options:
        st.info("No feature-importance data is available in the analytics bundle.", icon="ℹ️")
        return

    chosen = st.selectbox(
        "Feature signal",
        list(options.keys()),
        key="feature_signal_choice",
        help="Different methods answer different questions. Agreement is informative; disagreement is not a bug.",
    )
    caption, values, color = options[chosen]
    st.caption(caption)
    st.plotly_chart(
        importance_bar(values, chosen, color=color, labels=FIELD_SHORT, top_n=16),
        use_container_width=True,
        config=PLOTLY_CONFIG,
    )

    table = pd.DataFrame(
        [
            {
                "Feature": FIELD_LABELS.get(name, name),
                "Raw feature": name,
                "Score": value,
            }
            for name, value in sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)
        ]
    )
    st.dataframe(
        table.head(30).style.format({"Score": "{:.6f}"}),
        width="stretch",
        hide_index=True,
        height=320,
    )
    st.download_button(
        "Download feature-signal CSV",
        table.to_csv(index=False).encode("utf-8"),
        file_name="feature_signal.csv",
        mime="text/csv",
        icon="⬇️",
    )
    st.caption(
        "Correlation, mutual information, tree gain, permutation importance and "
        "SHAP are not interchangeable. None of them establishes causation. The "
        "saved pipelines require all 29 features; no feature was removed at "
        "inference time."
    )


def _distributions(df: pd.DataFrame) -> None:
    st.caption(
        "Distributions describe the original preprocessed dataset. They are "
        "descriptive, not model explanations."
    )
    left, right = st.columns([1.2, 0.8])
    with left:
        feature = st.selectbox(
            "Numeric feature",
            NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("fasting_glucose_mg_dl"),
            key="numeric_feature_choice",
            format_func=lambda name: FIELD_LABELS.get(name, name),
        )
        st.plotly_chart(
            numeric_distribution(df, feature),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
    with right:
        categorical = st.selectbox(
            "Categorical feature",
            CATEGORICAL_FEATURES,
            index=CATEGORICAL_FEATURES.index("diabetes_medication"),
            key="categorical_feature_choice",
            format_func=lambda name: FIELD_LABELS.get(name, name),
        )
        st.plotly_chart(
            categorical_distribution(df, categorical),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
        st.plotly_chart(
            category_positive_rates(df, categorical),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )


def _data_quality(bundle: dict, df: pd.DataFrame) -> None:
    left, right = st.columns([0.85, 1.15])
    with left:
        st.plotly_chart(
            class_donut(dataset_class_distribution(df)),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
        st.caption(
            f"{DATASET_STATS['positive_rows']:,} positive rows vs "
            f"{DATASET_STATS['negative_rows']:,} negative rows. "
            "The target is not balanced."
        )
    with right:
        correlation = bundle.get("correlation", {})
        if correlation:
            st.plotly_chart(
                correlation_heatmap(correlation["columns"], correlation["values"]),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
        else:
            st.info("Correlation matrix is unavailable.", icon="ℹ️")

    section_header(
        "Redundancy",
        "Highly correlated numeric pairs",
        "These pairs carry overlapping information. They are documented rather than "
        "removed because the saved pipelines expect the complete schema.",
    )
    pairs = bundle.get("high_correlation_pairs", [])
    if pairs:
        pair_table = pd.DataFrame(pairs, columns=["Feature A", "Feature B", "|Pearson r|"])
        st.dataframe(
            pair_table.style.format({"|Pearson r|": "{:.3f}"}),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No pair exceeded the |r| ≥ 0.70 threshold.", icon="ℹ️")

    st.markdown("### Numeric summary")
    summary = df[NUMERIC_FEATURES].describe().T.reset_index().rename(columns={"index": "Feature"})
    st.dataframe(
        summary.style.format(
            {column: "{:.3f}" for column in summary.columns if column != "Feature"}
        ),
        width="stretch",
        hide_index=True,
        height=420,
    )
    st.caption(
        f"Missing values: {int(df.isna().sum().sum()):,} · duplicate rows: "
        f"{int(df.duplicated().sum()):,} · model features: {len(FEATURE_ORDER)}."
    )


def render_analytics(registry: ModelRegistry, selected_key: str | None) -> None:
    page_intro(
        "Evidence layer",
        "Model analytics",
        "Interactive Plotly views of the verified hold-out evaluation, reproduced "
        "curves, feature signal and dataset structure. The sidebar-selected model is "
        "highlighted where relevant — it is not automatically the best model.",
    )
    bundle = get_analytics_bundle()
    metrics_df = model_metrics_frame()
    df = load_dataset()
    active = registry.get(selected_key) if selected_key else None

    best = MODEL_SPECS["tuned_xgboost_model"]
    metric_grid(
        [
            {
                "label": "Best PR-AUC",
                "value": metric(best["test"]["pr_auc"]),
                "sub": f"{best['display']} · primary ranking metric.",
                "tone": "cyan",
            },
            {
                "label": "Best ROC-AUC",
                "value": metric(best["test"]["roc_auc"]),
                "sub": "Tuned XGBoost · ranking performance.",
                "tone": "blue",
            },
            {
                "label": "Highest accuracy",
                "value": metric(
                    max(spec["test"]["accuracy"] for spec in MODEL_SPECS.values())
                ),
                "sub": "SVM — but only 0.1713 PR-AUC. Accuracy is not the rank.",
                "tone": "warn",
            },
            {
                "label": "Active model",
                "value": active.display if active else "–",
                "sub": "Controlled by the sidebar; drives new predictions.",
                "tone": "violet",
            },
        ]
    )

    if active:
        metric_tiles(active)
        st.caption(
            f"Active inference model: **{active.display}**. Test PR-AUC "
            f"{metric(active.metrics.get('pr_auc'))}, ROC-AUC "
            f"{metric(active.metrics.get('roc_auc'))}. "
            f"PR-AUC rank #{active.rank_pr_auc} of 6."
        )
    else:
        st.warning("No active saved model is available.", icon="⚠️")

    tabs = st.tabs(
        ["Leaderboard", "Curves & matrices", "Feature signal", "Distributions", "Data quality"]
    )
    with tabs[0]:
        _leaderboard(metrics_df, selected_key)
    with tabs[1]:
        _curves_and_matrices(bundle, registry, selected_key)
    with tabs[2]:
        _feature_signal(bundle, selected_key)
    with tabs[3]:
        _distributions(df)
    with tabs[4]:
        _data_quality(bundle, df)

    st.caption(
        f"Analytics bundle generated at {bundle.get('generated_at', 'unknown')}. "
        "Charts use the original project data and saved artifacts; no chart is "
        "illustrative or simulated."
    )
    disclaimer()
