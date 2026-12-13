"""Premium sidebar navigation and model configuration."""

from __future__ import annotations

import streamlit as st

from services.model_loader import ModelRegistry
from utils.config import APP_NAME, DATASET_STATS, MODEL_SPECS
from utils.helpers import esc, metric, pct

NAV_OPTIONS = [
    "Home",
    "Patient Assessment",
    "Model Analytics",
    "Data Insights",
    "About Project",
]

_NAV_HINTS = {
    "Home": "Command center",
    "Patient Assessment": "Run real inference",
    "Model Analytics": "Metrics & Plotly",
    "Data Insights": "Evidence-based insights",
    "About Project": "Method & transparency",
}


def navigate_to(page: str) -> None:
    if page in NAV_OPTIONS:
        st.session_state["pending_nav"] = page
        st.rerun()


def _brand() -> None:
    st.markdown(
        f"""
        <div class="sidebar-brand">
          <div class="brand-mark">
            <div class="brand-orb">◈</div>
            <div>
              <div class="brand-name">{esc(APP_NAME)}</div>
              <div class="brand-sub">Clinical AI workspace</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _model_info(registry: ModelRegistry, selected_key: str | None) -> None:
    loaded = registry.get(selected_key) if selected_key else None
    if loaded is None:
        st.markdown(
            '<div class="model-info-card"><div class="model-info-name">'
            "No active model</div><div class=\"sidebar-footnote\">"
            "Select a successfully loaded artifact to enable inference.</div></div>",
            unsafe_allow_html=True,
        )
        return
    test = loaded.metrics
    st.markdown(
        f"""
        <div class="model-info-card">
          <div class="model-info-top">
            <div class="model-info-name">{esc(loaded.display)}</div>
            <div class="status-dot">ready</div>
          </div>
          <div class="model-mini-metrics">
            <div class="mini-metric"><div class="v">{metric(test.get('pr_auc'))}</div><div class="k">PR-AUC</div></div>
            <div class="mini-metric"><div class="v">{metric(test.get('roc_auc'))}</div><div class="k">ROC-AUC</div></div>
            <div class="mini-metric"><div class="v">{metric(test.get('f1'))}</div><div class="k">F1</div></div>
          </div>
          <div class="sidebar-footnote">
            Rank #{loaded.rank_pr_auc} by test PR-AUC · threshold 0.50<br>
            Artifact loaded read-only from the original project.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(registry: ModelRegistry) -> str:
    # Apply a queued page change before the radio widget is instantiated.
    if "pending_nav" in st.session_state:
        pending = st.session_state.pop("pending_nav")
        if pending in NAV_OPTIONS:
            st.session_state["nav_page"] = pending

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in NAV_OPTIONS:
        st.session_state["nav_page"] = "Home"

    with st.sidebar:
        _brand()
        st.markdown('<div class="nav-label">Workspace</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            NAV_OPTIONS,
            key="nav_page",
            label_visibility="collapsed",
        )
        st.markdown(
            f'<div class="sidebar-footnote" style="margin:-0.25rem 0 0 0.35rem;">'
            f"{esc(_NAV_HINTS.get(page, ''))}</div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="nav-label">Model configuration</div>', unsafe_allow_html=True
        )

        available_keys = registry.available_keys
        if not available_keys:
            st.error(
                "No saved model could be validated. Prediction is disabled. "
                "See About Project for the loader report.",
                icon="⚠️",
            )
            selected_key = None
        else:
            if (
                "selected_model" not in st.session_state
                or st.session_state["selected_model"] not in available_keys
            ):
                st.session_state["selected_model"] = registry.default_key or available_keys[0]

            selected_key = st.selectbox(
                "Active inference model",
                options=available_keys,
                format_func=lambda key: MODEL_SPECS[key]["display"],
                key="selected_model",
                help=(
                    "The selected saved pipeline is used for every new prediction. "
                    "Changing it does not retrain or modify any model."
                ),
            )

        _model_info(registry, selected_key)

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-label">Dataset</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="kpi-strip" style="grid-template-columns:1fr 1fr;margin-top:0;">
              <div class="kpi"><div class="v">{DATASET_STATS['rows']:,}</div><div class="k">rows</div></div>
              <div class="kpi"><div class="v">{DATASET_STATS['features']}</div><div class="k">features</div></div>
              <div class="kpi"><div class="v">{pct(DATASET_STATS['positive_rate'], 2)}</div><div class="k">positive</div></div>
              <div class="kpi"><div class="v">{len(available_keys)}/6</div><div class="k">models loaded</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if registry.unavailable:
            with st.expander(f"Unavailable models · {len(registry.unavailable)}", expanded=False):
                for key, reason in registry.unavailable.items():
                    st.caption(f"**{MODEL_SPECS.get(key, {}).get('display', key)}** — {reason}")

        st.markdown(
            '<div class="sidebar-footnote" style="margin-top:1rem;">'
            "Research & educational use only. Not a medical device. "
            "No insulin dose is calculated or recommended.</div>",
            unsafe_allow_html=True,
        )

    return page
