"""Home / AI command center."""

from __future__ import annotations

import streamlit as st

from components.cards import model_grid
from components.charts import PLOTLY_CONFIG, class_donut
from components.layout import (
    disclaimer,
    hero,
    kpi_strip,
    metric_grid,
    section_header,
)
from components.sidebar import navigate_to
from services.analytics_service import dataset_class_distribution, get_analytics_bundle
from services.model_loader import ModelRegistry
from utils.config import (
    APP_TAGLINE,
    CLASS_BALANCE_VERDICT,
    DATASET_STATS,
    DEFAULT_MODEL_KEY,
    MODEL_SPECS,
)
from utils.helpers import metric, pct


def render_home(registry: ModelRegistry, selected_key: str | None) -> None:
    active = registry.get(selected_key) if selected_key else None
    active_name = active.display if active else "No active model"
    active_pr = active.metrics.get("pr_auc", 0.0) if active else 0.0
    hero(active_name, active_pr)

    best = MODEL_SPECS[DEFAULT_MODEL_KEY]
    metric_grid(
        [
            {
                "label": "Modelling rows",
                "value": f"{DATASET_STATS['rows']:,}",
                "sub": f"{DATASET_STATS['raw_rows']:,} raw rows before cleaning.",
                "tone": "cyan",
            },
            {
                "label": "Positive rate",
                "value": pct(DATASET_STATS["positive_rate"], 2),
                "sub": f"{DATASET_STATS['positive_rows']:,} Yes rows · severe imbalance.",
                "tone": "warn",
            },
            {
                "label": "Model features",
                "value": str(DATASET_STATS["features"]),
                "sub": "23 numeric · 6 categorical · exact saved schema.",
                "tone": "blue",
            },
            {
                "label": "Best test PR-AUC",
                "value": metric(best["test"]["pr_auc"]),
                "sub": f"{best['display']} · primary ranking metric.",
                "tone": "violet",
            },
        ]
    )

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        section_header(
            "System overview",
            "One workspace, six original inference engines",
            "The sidebar model selector controls the actual saved pipeline used for "
            "every new prediction. Analytics and insights always state which model "
            "is active.",
        )
        model_grid(registry, selected_key)

        st.markdown(
            f"""
            <div class="glass-card" style="margin-top:0.9rem;">
              <div class="eyebrow">Current operating point</div>
              <h3>{active_name}</h3>
              <p>{CLASS_BALANCE_VERDICT}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        kpi_strip(
            [
                ("Train rows", f"{DATASET_STATS['train_rows']:,}"),
                ("Test rows", f"{DATASET_STATS['test_rows']:,}"),
                ("Test positives", f"{DATASET_STATS['test_positive_rows']:,}"),
                ("Models loaded", f"{len(registry.available_keys)} / 6"),
                ("Target", "insulin_use · Yes/No"),
            ]
        )

    with right:
        section_header("Dataset pulse", "Class distribution")
        distribution = dataset_class_distribution()
        st.plotly_chart(
            class_donut(distribution),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
        st.caption(
            "The preprocessed table is highly imbalanced. A model that always "
            "predicts 'No' would already reach 97.2% accuracy, which is why the "
            "application leads with PR-AUC, recall, F1/F2 and confusion matrices."
        )

    section_header(
        "Workflow",
        "From patient record to transparent model output",
        "Three steps: enter the 27 raw fields, run the selected saved pipeline, then "
        "inspect the result together with model limitations and feature contributions.",
    )
    step_columns = st.columns(3)
    steps = [
        (
            "01",
            "Assess",
            "Enter or load a dataset example in the patient assessment form. The two "
            "derived features are computed with the same rules used before training.",
        ),
        (
            "02",
            "Infer",
            "The selected saved pipeline receives the exact 29-column schema. No "
            "retraining, resampling, or replacement model is used.",
        ),
        (
            "03",
            "Explain",
            "Inspect the class decision, raw model score, verified test metrics, and — "
            "for tree models — signed per-patient SHAP contributions.",
        ),
    ]
    for column, (number, title, body) in zip(step_columns, steps):
        with column:
            st.markdown(
                f"""
                <div class="glass-card" style="height:100%;">
                  <div class="eyebrow">Step {number}</div>
                  <h3>{title}</h3>
                  <p>{body}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    section_header(
        "Navigate",
        "Where to go next",
        "Every page uses the same selected model where inference or model context is "
        "relevant.",
    )
    nav_columns = st.columns(3)
    with nav_columns[0]:
        if st.button("Open patient assessment", icon="➕", width="stretch"):
            navigate_to("Patient Assessment")
    with nav_columns[1]:
        if st.button("Explore model analytics", icon="📊", width="stretch"):
            navigate_to("Model Analytics")
    with nav_columns[2]:
        if st.button("Read data insights", icon="🔎", width="stretch"):
            navigate_to("Data Insights")

    bundle = get_analytics_bundle()
    generated = bundle.get("generated_at", "not recorded")
    st.caption(
        f"Project: {APP_TAGLINE}. Precomputed analytics: {generated}. "
        "All evaluation metrics are verified hold-out results from the original "
        "project artifacts."
    )
    disclaimer()
