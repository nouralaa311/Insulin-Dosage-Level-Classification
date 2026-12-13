"""Patient assessment and real saved-pipeline inference."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from components.cards import (
    contribution_summary,
    metric_tiles,
    result_card,
)
from components.charts import PLOTLY_CONFIG, confusion_heatmap, contribution_bar
from components.forms import render_patient_form
from components.layout import (
    disclaimer,
    empty_state,
    page_intro,
    section_header,
)
from services.model_loader import ModelRegistry
from services.prediction_service import (
    contribution_frame,
    explain_prediction,
    predict_with_model,
)
from utils.helpers import metric
from utils.validation import ValidationError


def _store_prediction(result, contributions, reason, extras) -> None:
    st.session_state["prediction_result"] = result
    st.session_state["prediction_contributions"] = contributions
    st.session_state["prediction_explanation_reason"] = reason
    st.session_state["prediction_extras"] = extras
    st.session_state["prediction_timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    history = list(st.session_state.get("prediction_history", []))
    history.insert(
        0,
        {
            "Time": st.session_state["prediction_timestamp"],
            "Model": result.model_display,
            "Prediction": result.label,
            "Positive score": round(result.positive_probability, 4),
            "Threshold": result.threshold,
        },
    )
    st.session_state["prediction_history"] = history[:8]


def render_prediction(registry: ModelRegistry, selected_key: str | None) -> None:
    page_intro(
        "Clinical inference",
        "Patient assessment",
        "Enter a patient record and run the currently selected saved pipeline. The "
        "form requests the 27 raw inputs; BMI category and average glucose are "
        "derived with the project's exact preprocessing rules.",
    )

    active = registry.get(selected_key) if selected_key else None
    if active is None:
        empty_state(
            "◇",
            "Inference is unavailable",
            "No saved model passed loading and schema validation. Open About Project "
            "for the loading report.",
        )
        return

    metric_tiles(active)
    st.caption(
        f"Active inference engine: **{active.display}** · "
        f"artifact: `{active.path.name}` · verified test PR-AUC "
        f"{metric(active.metrics.get('pr_auc'))}. Changing the sidebar selector "
        "changes the engine used for the next prediction."
    )

    submitted, values = render_patient_form()

    if submitted:
        try:
            result = predict_with_model(active, values)
            contributions, reason, extras = explain_prediction(active, values)
            st.session_state["last_inputs"] = values
            _store_prediction(result, contributions, reason, extras)
            st.success(
                f"Prediction completed with {active.display}. "
                "Review the result and limitations below.",
                icon="✅",
            )
        except ValidationError as exc:
            st.error(f"Please correct the input record: {exc}", icon="⚠️")
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            st.error(
                f"Inference failed with the selected saved model: "
                f"{type(exc).__name__}: {exc}",
                icon="⚠️",
            )

    result = st.session_state.get("prediction_result")
    contributions = st.session_state.get("prediction_contributions")
    reason = st.session_state.get("prediction_explanation_reason")
    extras = st.session_state.get("prediction_extras", {})

    if result is None:
        section_header(
            "Result",
            "Ready when the record is complete",
            "Run the form above. The output will include the class decision, raw "
            "positive-class score, model identity, verified metrics and limitations.",
        )
        empty_state(
            "✦",
            "No prediction in this session",
            "Complete the patient form or load a dataset sample, then run inference "
            "with the selected model.",
        )
        disclaimer()
        return

    section_header(
        "Result",
        "Model output & interpretation",
        "The active model may differ from the model that produced an older result. "
        "Re-run at any time to use the current sidebar selection.",
    )

    if result.model_key != selected_key:
        st.warning(
            f"The latest result was produced by **{result.model_display}**, but the "
            f"active sidebar model is **{active.display}**. Re-run the stored record "
            "to compare or to obtain a result from the active model.",
            icon="⚠️",
        )
        if st.button("Re-run last record with active model", icon="🔄", type="primary"):
            last_inputs = st.session_state.get("last_inputs")
            if last_inputs:
                try:
                    result = predict_with_model(active, last_inputs)
                    contributions, reason, extras = explain_prediction(active, last_inputs)
                    _store_prediction(result, contributions, reason, extras)
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Re-run failed: {type(exc).__name__}: {exc}", icon="⚠️")

    result_card(result, registry.get(result.model_key) or active)

    result_tabs = st.tabs(["Explanation", "Input record", "Active model card"])
    with result_tabs[0]:
        if contributions:
            st.plotly_chart(
                contribution_bar(contributions),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
            contribution_summary(contributions)

            if extras.get("all_zero"):
                st.caption(
                    "All shown contributions are zero at machine precision because "
                    f"the model output is saturated at P(Yes) = "
                    f"{result.positive_probability:.4f}. The zero decomposition is "
                    "the correct explanation for this record: no feature moves the "
                    "model output materially in the explainer's output space."
                )

            top_positive = extras.get("top_positive") or []
            top_negative = extras.get("top_negative") or []
            if top_positive:
                text = ", ".join(
                    f"{item['label']} ({item['value']}) "
                    f"{item['contribution']:+.4f}"
                    for item in top_positive
                )
                st.caption(f"Top contributors toward **Yes**: {text}")
            if top_negative:
                text = ", ".join(
                    f"{item['label']} ({item['value']}) "
                    f"{item['contribution']:+.4f}"
                    for item in top_negative
                )
                st.caption(f"Top contributors toward **No**: {text}")

            if extras.get("base_value") is not None:
                space = extras.get("output_space")
                if space == "probability":
                    unit = "probability of Yes"
                    relation = "base + sum = model P(Yes)"
                else:
                    unit = "log-odds of Yes (raw margin)"
                    relation = "base + sum = log-odds of model P(Yes)"
                st.caption(
                    f"SHAP explainer: {extras.get('explainer', 'SHAP')} · output "
                    f"space: {unit} · {relation}. Model P(Yes) = "
                    f"{result.positive_probability:.4f}; base value = "
                    f"{extras['base_value']:+.4f}; reconstruction = "
                    f"{extras.get('reconstruction', 0.0):+.4f}; additivity error "
                    f"= {extras.get('additivity_error', 0.0):.1e}. Contributions "
                    "are signed toward Yes and explain this model's output, not a "
                    "clinical mechanism."
                )
        else:
            st.info(
                reason
                or "Per-patient explanations are not available for this model.",
                icon="ℹ️",
            )
            st.markdown(
                "Global feature importance and permutation importance are "
                "available in **Model Analytics**. No explanation is shown when an "
                "explainer cannot be validated for the selected saved artifact."
            )

    with result_tabs[1]:
        st.caption(
            "This is the exact 29-column record sent to the selected saved pipeline. "
            "The two final rows are deterministically derived from the raw inputs."
        )
        st.dataframe(
            contribution_frame(result),
            width="stretch",
            hide_index=True,
            height=610,
        )
        st.download_button(
            "Download input record as CSV",
            contribution_frame(result).to_csv(index=False).encode("utf-8"),
            file_name="insulin_use_input_record.csv",
            mime="text/csv",
            icon="⬇️",
        )

    with result_tabs[2]:
        loaded = registry.get(result.model_key) or active
        metric_tiles(loaded)
        st.markdown(f"**{loaded.display}** — {loaded.spec.get('family', '')}")
        st.caption(loaded.spec.get("notes", ""))
        st.plotly_chart(
            confusion_heatmap(loaded.confusion_matrix, loaded.display),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
        metrics_table = pd.DataFrame(
            [
                {"Split": split.title(), "PR-AUC": values_.get("pr_auc"), "ROC-AUC": values_.get("roc_auc"),
                 "Precision": values_.get("precision"), "Recall": values_.get("recall"),
                 "F1": values_.get("f1"), "F2": values_.get("f2"), "Accuracy": values_.get("accuracy")}
                for split, values_ in (("train", loaded.train_metrics), ("test", loaded.metrics))
            ]
        )
        st.dataframe(
            metrics_table.style.format(
                {column: "{:.4f}" for column in metrics_table.columns if column != "Split"}
            ),
            width="stretch",
            hide_index=True,
        )

    history = st.session_state.get("prediction_history", [])
    if history:
        with st.expander(f"Prediction history · {len(history)} recent result(s)", expanded=False):
            st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)
            if st.button("Clear history", icon="🗑️", key="clear_prediction_history"):
                st.session_state["prediction_history"] = []
                st.rerun()

    disclaimer()
