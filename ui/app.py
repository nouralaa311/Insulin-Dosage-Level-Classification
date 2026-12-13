"""Insulin Use Classification — premium Streamlit application.

Launch from the project root:

    python -m streamlit run ui/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the UI directory importable regardless of the current working directory.
UI_DIR = Path(__file__).resolve().parent
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

import streamlit as st

from components.layout import footer, inject_css
from components.sidebar import render_sidebar
from pages.about import render_about
from pages.analytics import render_analytics
from pages.home import render_home
from pages.insights import render_insights
from pages.prediction import render_prediction
from services.model_loader import get_model_registry
from utils.config import APP_NAME, DEFAULT_MODEL_KEY

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

# Session defaults -----------------------------------------------------------
st.session_state.setdefault("nav_page", "Home")
st.session_state.setdefault("prediction_history", [])

registry = get_model_registry()
st.session_state.setdefault(
    "selected_model",
    registry.default_key or DEFAULT_MODEL_KEY,
)

page = render_sidebar(registry)
selected_key = st.session_state.get("selected_model")

ROUTES = {
    "Home": render_home,
    "Patient Assessment": render_prediction,
    "Model Analytics": render_analytics,
    "Data Insights": render_insights,
    "About Project": render_about,
}

renderer = ROUTES.get(page, render_home)

try:
    renderer(registry, selected_key)
except Exception as exc:  # noqa: BLE001 - last-resort user-facing guard
    st.error(
        "This page hit an unexpected error. The original project artifacts were not "
        "modified. Expand the details for diagnostics.",
        icon="⚠️",
    )
    with st.expander("Error details", expanded=True):
        st.exception(exc)

footer()
