"""Deterministic, evidence-based insight generation.

Every insight is derived from the project's actual dataset, saved-model
evaluation results, or reproduced feature analyses.  The engine does not
invent clinical interpretations and explicitly distinguishes association
from causation.
"""

from __future__ import annotations

from typing import Any

from services.prediction_service import FeatureContribution, PredictionResult
from utils.config import (
    CLASS_BALANCE_VERDICT,
    HIGH_CORRELATION_PAIRS,
    MEDICATION_EFFECT,
    MODEL_SPECS,
    TOP_MUTUAL_INFORMATION,
    TOP_TARGET_CORRELATION,
)
from utils.helpers import metric, pct


def _insight(
    title: str,
    body: str,
    tone: str = "info",
    category: str = "General",
    evidence: str | None = None,
) -> dict[str, Any]:
    return {
        "title": title,
        "body": body,
        "tone": tone,
        "category": category,
        "evidence": evidence,
    }


def _top_dict_items(values: dict[str, float], n: int = 5) -> list[tuple[str, float]]:
    return sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)[:n]


def dataset_insights(
    profile: dict[str, Any] | None = None,
    bundle: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    profile = profile or {}
    bundle = bundle or {}
    rows = profile.get("rows")
    target = profile.get("target_counts", {})
    rates = profile.get("target_rates", {})
    insights: list[dict[str, Any]] = []

    if rows:
        insights.append(
            _insight(
                "Severe class imbalance",
                (
                    f"The modelling table contains {rows:,} rows, of which "
                    f"{target.get('Yes', 0):,} ({pct(rates.get('Yes', 0))}) are "
                    f"insulin-use positive. {CLASS_BALANCE_VERDICT}"
                ),
                "warning",
                "Dataset",
                f"target_counts={target}",
            )
        )

    missing = profile.get("missing_total")
    duplicates = profile.get("duplicate_rows")
    if missing is not None:
        insights.append(
            _insight(
                "Clean modelling table",
                (
                    f"The preprocessed dataset has {missing:,} missing values and "
                    f"{duplicates:,} duplicate rows. The 29 model features are "
                    "therefore fully populated, so no inference-time imputation is "
                    "needed for the UI's validated inputs."
                ),
                "good",
                "Data quality",
                f"missing={missing}; duplicates={duplicates}",
            )
        )

    counts = profile.get("category_counts", {})
    diabetes_type = counts.get("diabetes_type", {})
    if diabetes_type:
        dominant = max(diabetes_type.items(), key=lambda item: item[1])
        total = sum(diabetes_type.values()) or 1
        insights.append(
            _insight(
                "Dominant diabetes category",
                (
                    f"'{dominant[0]}' accounts for {dominant[1]:,} of "
                    f"{total:,} rows ({pct(dominant[1] / total)}). Rare categories "
                    "such as Type 1 and gestational diabetes are represented by "
                    "very few rows, so category-specific conclusions are fragile."
                ),
                "info",
                "Dataset",
                f"diabetes_type={diabetes_type}",
            )
        )

    insights.append(
        _insight(
            "Treatment context is strongly associated with the target",
            (
                f"In the dataset, all {MEDICATION_EFFECT['no_rows']:,} rows with "
                "diabetes_medication = No are insulin-use negative. Among the "
                f"{MEDICATION_EFFECT['yes_rows']:,} rows with medication = Yes, "
                f"{MEDICATION_EFFECT['yes_positive_rows']:,} "
                f"({pct(MEDICATION_EFFECT['yes_positive_rate'])}) are positive. "
                "This is a strong non-causal association, not proof that one "
                "variable causes the other, and it dominates several models."
            ),
            "warning",
            "Dataset",
            "diabetes_medication cross-tabulation",
        )
    )

    pairs = bundle.get("high_correlation_pairs") or [
        [a, b, value] for a, b, value in HIGH_CORRELATION_PAIRS
    ]
    if pairs:
        pair_text = "; ".join(
            f"{a} ↔ {b} (|r|={value:.3f})" for a, b, value in pairs[:4]
        )
        insights.append(
            _insight(
                "Redundant measurements exist",
                (
                    f"Several numeric features carry overlapping information: "
                    f"{pair_text}. This is expected for derived glucose and "
                    "anthropometric variables, and it is why univariate correlation "
                    "alone is not a feature-selection rule."
                ),
                "info",
                "Feature redundancy",
                "absolute Pearson correlation ≥ 0.70",
            )
        )

    insights.append(
        _insight(
            "29 model features, 27 user inputs",
            (
                "The saved pipelines expect 29 columns. The interface requests the "
                "27 raw inputs and derives bmi_category and average_glucose with the "
                "same deterministic rules used before training. The constant "
                "diabetes_complication_count column was removed during training and "
                "is not requested."
            ),
            "info",
            "Schema",
            "saved pipeline feature_names_in_",
        )
    )
    return insights


def model_insights(bundle: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    bundle = bundle or {}
    metrics = bundle.get("model_metrics", {})
    insights: list[dict[str, Any]] = []

    ranked = sorted(
        (
            (key, spec["test"]["pr_auc"])
            for key, spec in MODEL_SPECS.items()
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    best_key, best_pr = ranked[0]
    best = MODEL_SPECS[best_key]
    second_key, second_pr = ranked[1]
    insights.append(
        _insight(
            "Best hold-out model by PR-AUC",
            (
                f"{best['display']} leads with Test PR-AUC {metric(best_pr)} and "
                f"Test ROC-AUC {metric(best['test']['roc_auc'])}. The next model, "
                f"{MODEL_SPECS[second_key]['display']}, reaches PR-AUC "
                f"{metric(second_pr)}. PR-AUC is the primary ranking metric because "
                "the positive class is only 2.77% of the data."
            ),
            "good",
            "Model selection",
            f"PR-AUC ranking: {ranked}",
        )
    )

    insights.append(
        _insight(
            "Accuracy would choose the wrong model",
            (
                "SVM has the highest Test accuracy (0.9338), yet its Test PR-AUC is "
                "only 0.1713. Tuned XGBoost has lower accuracy (0.9099) but much "
                "better PR-AUC (0.2933). With severe imbalance, a high accuracy can "
                "coexist with poor positive-class detection."
            ),
            "warning",
            "Evaluation",
            "verified hold-out metrics",
        )
    )

    gaps = []
    for key, spec in MODEL_SPECS.items():
        gap = spec["train"]["pr_auc"] - spec["test"]["pr_auc"]
        gaps.append((key, gap, spec))
    gaps.sort(key=lambda item: item[1], reverse=True)
    worst_key, worst_gap, worst_spec = gaps[0]
    xgb_gap = (
        MODEL_SPECS["tuned_xgboost_model"]["train"]["pr_auc"]
        - MODEL_SPECS["tuned_xgboost_model"]["test"]["pr_auc"]
    )
    insights.append(
        _insight(
            "Overfitting is visible in the PR-AUC gap",
            (
                f"{worst_spec['display']} has the largest train-to-test PR-AUC gap "
                f"({worst_gap:.4f}: {worst_spec['train']['pr_auc']:.4f} train vs "
                f"{worst_spec['test']['pr_auc']:.4f} test). Tuned XGBoost has one of "
                f"the smallest gaps ({xgb_gap:.4f}), which supports its use as the "
                "default inference model alongside its best PR-AUC."
            ),
            "warning",
            "Overfitting",
            f"gaps={[(k, round(g, 4)) for k, g, _ in gaps]}",
        )
    )

    xgb = MODEL_SPECS["tuned_xgboost_model"]["test"]
    cm = MODEL_SPECS["tuned_xgboost_model"]["confusion_matrix"]
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    insights.append(
        _insight(
            "Tuned XGBoost at the 0.5 threshold",
            (
                f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}. The model "
                f"recalls every positive case ({tp} of {tp + fn}) but produces "
                f"{fp} false positives, giving precision "
                f"{metric(xgb['precision'])} and recall {metric(xgb['recall'])}. "
                "The 0.5 threshold is a model default, not a clinically optimised "
                "operating point."
            ),
            "info",
            "Confusion matrix",
            f"cm={cm}",
        )
    )

    if metrics:
        insights.append(
            _insight(
                "Selected model is not automatically the best model",
                (
                    "The sidebar controls the actual inference engine. Model "
                    "Analytics and Data Insights compare it with every verified "
                    "model, so exploratory selections are not confused with the "
                    "project's best-performing artifact."
                ),
                "info",
                "Transparency",
                "sidebar selection vs leaderboard",
            )
        )
    return insights


def feature_insights(bundle: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    bundle = bundle or {}
    insights: list[dict[str, Any]] = []

    mi = bundle.get("mutual_information") or {}
    if mi:
        top = _top_dict_items(mi, 5)
        text = "; ".join(f"{name} ({value:.5f})" for name, value in top)
        insights.append(
            _insight(
                "Highest mutual information",
                (
                    f"The strongest univariate information scores are: {text}. "
                    "Mutual information captures non-linear dependence, but it is "
                    "still an association measured in this dataset, not a causal "
                    "claim."
                ),
                "info",
                "Features",
                "mutual_info_classif with ordinal-encoded categories",
            )
        )
    elif TOP_MUTUAL_INFORMATION:
        text = "; ".join(f"{name} ({value:.5f})" for name, value in TOP_MUTUAL_INFORMATION[:5])
        insights.append(
            _insight(
                "Highest mutual information",
                f"Verified scores: {text}.",
                "info",
                "Features",
                "notebook feature analysis",
            )
        )

    corr = bundle.get("target_correlation") or {}
    if corr:
        top = _top_dict_items(corr, 5)
        text = "; ".join(f"{name} ({value:+.4f})" for name, value in top)
        insights.append(
            _insight(
                "Strongest univariate correlations with insulin use",
                (
                    f"Point-biserial correlations: {text}. These are modest in "
                    "magnitude, which is typical for a rare, multifactorial target; "
                    "weak correlation does not mean a feature is useless to a "
                    "multivariate model."
                ),
                "info",
                "Features",
                "Pearson correlation with 0/1 target",
            )
        )
    elif TOP_TARGET_CORRELATION:
        text = "; ".join(f"{name} ({value:+.4f})" for name, value in TOP_TARGET_CORRELATION[:5])
        insights.append(
            _insight(
                "Strongest univariate correlations",
                f"Verified correlations: {text}.",
                "info",
                "Features",
                "notebook feature analysis",
            )
        )

    tree = bundle.get("tree_importance", {})
    xgb_tree = tree.get("tuned_xgboost_model", {})
    if xgb_tree:
        top = _top_dict_items(xgb_tree, 5)
        text = "; ".join(f"{name} ({value:.4f})" for name, value in top)
        insights.append(
            _insight(
                "Tuned XGBoost's split-based importance is highly concentrated",
                (
                    f"Tree gain importance is dominated by: {text}. This mirrors the "
                    "treatment-context association and means the model's apparent "
                    "skill is concentrated in a small number of variables. Tree gain "
                    "importance can favour variables used in many splits and is not "
                    "a causal effect size."
                ),
                "warning",
                "Features",
                "XGBoost feature_importances_ aggregated to original columns",
            )
        )

    perm = bundle.get("permutation_importance", {}).get("tuned_xgboost_model", {})
    if perm:
        top = sorted(perm.items(), key=lambda item: item[1]["mean"], reverse=True)[:5]
        text = "; ".join(
            f"{name} ({value['mean']:.4f} ± {value['std']:.4f})"
            for name, value in top
        )
        insights.append(
            _insight(
                "Permutation importance confirms a concentrated signal",
                (
                    f"Dropping and shuffling features on the hold-out set gives: "
                    f"{text}. Permutation importance measures the drop in PR-AUC "
                    "when a feature's information is destroyed; correlated features "
                    "can share or mask importance."
                ),
                "info",
                "Features",
                "5-repeat permutation importance, scoring=average_precision",
            )
        )

    shap_values = bundle.get("shap_global", {})
    if shap_values:
        top = _top_dict_items(shap_values, 4)
        text = "; ".join(f"{name} ({value:.4f})" for name, value in top)
        insights.append(
            _insight(
                "Global SHAP summary",
                (
                    f"Mean absolute SHAP contributions for Tuned XGBoost: {text}. "
                    "SHAP explains the model's output decomposition, not a clinical "
                    "mechanism."
                ),
                "info",
                "Explainability",
                "SHAP TreeExplainer on 400 hold-out rows",
            )
        )

    if bundle.get("high_correlation_pairs"):
        pairs = bundle["high_correlation_pairs"]
        text = "; ".join(f"{a} ↔ {b} ({value:.3f})" for a, b, value in pairs[:4])
        insights.append(
            _insight(
                "Correlated inputs can dilute importance rankings",
                (
                    f"Highly correlated pairs include: {text}. When two inputs carry "
                    "similar information, a model may split their importance "
                    "arbitrarily. This is a redundancy observation, not evidence "
                    "that either feature should be removed from the saved pipeline."
                ),
                "info",
                "Features",
                "absolute Pearson correlation ≥ 0.70",
            )
        )
    return insights


def prediction_insights(
    result: PredictionResult | None,
    contributions: list[FeatureContribution] | None = None,
    explanation_reason: str | None = None,
    extras: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    extras = extras or {}
    if result is None:
        return [
            _insight(
                "Run a patient assessment",
                (
                    "The prediction-specific insight panel activates after a real "
                    "inference call. It will report the selected model, the positive "
                    "score, the decision threshold, and the strongest signed SHAP "
                    "contributions for the selected model."
                ),
                "info",
                "Prediction",
                "no prediction in session state",
            )
        ]

    score = result.positive_probability
    verdict = "positive" if result.is_positive else "negative"
    insights = [
        _insight(
            f"Model output: {result.label}",
            (
                f"{result.model_display} returned a positive-class score of "
                f"{score:.4f} (negative-class score {result.negative_probability:.4f}) "
                f"using the saved pipeline's default 0.5 threshold. The classification "
                f"is {verdict}. This score is a model output, not a calibrated "
                "clinical probability."
            ),
            "warning" if result.is_positive else "good",
            "Prediction",
            f"model={result.model_key}; positive_probability={score:.6f}",
        )
    ]

    explainer_label = extras.get("explainer") or "SHAP explainer"
    output_space = extras.get("output_space")
    space_label = "probability" if output_space == "probability" else "log-odds"

    if contributions:
        increased = [c for c in contributions if c.contribution > 0][:3]
        decreased = [c for c in contributions if c.contribution < 0][:3]
        if increased:
            text = "; ".join(
                f"{c.label} ({c.value}) +{c.contribution:.4f}" for c in increased
            )
            insights.append(
                _insight(
                    "Features pushing the score upward",
                    (
                        f"Signed SHAP contributions toward the positive class: {text}. "
                        "These are model-relative contributions for this single "
                        "record, not causal clinical effects."
                    ),
                    "info",
                    "Explanation",
                    f"{explainer_label}, positive class, {space_label} space",
                )
            )
        if decreased:
            text = "; ".join(
                f"{c.label} ({c.value}) {c.contribution:.4f}" for c in decreased
            )
            insights.append(
                _insight(
                    "Features pushing the score downward",
                    (
                        f"Signed SHAP contributions away from the positive class: "
                        f"{text}. The direction is relative to this model and record."
                    ),
                    "info",
                    "Explanation",
                    f"{explainer_label}, positive class, {space_label} space",
                )
            )

        if extras.get("additivity_error") is not None:
            if extras.get("all_zero"):
                body = (
                    "Every contribution is zero at machine precision because the "
                    f"model output is saturated at P(Yes) = {score:.4f}. The zero "
                    "decomposition still reconstructs the model output exactly."
                )
            else:
                body = (
                    "SHAP additivity check passed: base value "
                    f"{extras.get('base_value', 0.0):+.4f} plus the contributions "
                    f"reconstructs {extras.get('reconstruction', 0.0):+.4f} in "
                    f"{space_label} space, against the model value "
                    f"{extras.get('target_value', 0.0):+.4f} "
                    f"(absolute error {extras.get('additivity_error', 0.0):.1e})."
                )
            insights.append(
                _insight(
                    "Explanation validation",
                    body,
                    "good",
                    "Explanation",
                    "SHAP additivity check, positive class",
                )
            )
    elif explanation_reason:
        insights.append(
            _insight(
                "Per-patient explanation not available",
                explanation_reason,
                "info",
                "Explanation",
                "explainer unavailable or failed validation",
            )
        )

    insights.append(
        _insight(
            "Limitations of this result",
            (
                "The model was trained on a synthetic-looking, severely imbalanced "
                "research dataset. A positive flag means the record resembles "
                "positive examples in that dataset; it does not establish a "
                "diagnosis, insulin requirement, dose, or treatment plan. Seek "
                "professional clinical assessment."
            ),
            "warning",
            "Safety",
            "application disclaimer",
        )
    )
    return insights
