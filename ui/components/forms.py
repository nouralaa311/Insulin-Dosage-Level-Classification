"""Patient assessment form with progressive disclosure and real validation."""

from __future__ import annotations

from typing import Any

import streamlit as st

from utils.config import (
    BASE_INPUT_FEATURES,
    DEFAULT_INPUT_VALUES,
    EXAMPLE_PROFILES,
    FIELD_GROUPS,
    FIELD_META,
    NUMERIC_FIELD_META,
)
from utils.validation import compute_average_glucose, compute_bmi_category


def _key(name: str) -> str:
    return f"field_{name}"


def initialise_widget_state() -> None:
    for name, meta in FIELD_META.items():
        st.session_state.setdefault(_key(name), meta["default"])


def current_values() -> dict[str, Any]:
    return {name: st.session_state.get(_key(name)) for name in BASE_INPUT_FEATURES}


def _set_values(values: dict[str, Any]) -> None:
    for name in BASE_INPUT_FEATURES:
        if name in values:
            st.session_state[_key(name)] = values[name]


def _example_button(profile_key: str, label: str, icon: str) -> None:
    if st.button(label, icon=icon, width="stretch", key=f"example_{profile_key}"):
        _set_values(EXAMPLE_PROFILES[profile_key]["values"])
        st.session_state["example_note"] = EXAMPLE_PROFILES[profile_key]["label"]
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("last_inputs", None)
        st.rerun()


def _reset_button() -> None:
    if st.button("Reset to dataset defaults", icon="🔄", width="stretch", key="reset_patient_form"):
        _set_values(DEFAULT_INPUT_VALUES)
        st.session_state.pop("example_note", None)
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("last_inputs", None)
        st.rerun()


def _numeric_widget(name: str) -> Any:
    meta = NUMERIC_FIELD_META[name]
    decimals = int(meta["decimals"])
    fmt = "%d" if decimals == 0 else f"%.{decimals}f"
    label = f"{meta['label']}"
    if meta.get("unit"):
        label = f"{label}  ·  {meta['unit']}"
    return st.number_input(
        label,
        min_value=meta["min"],
        max_value=meta["max"],
        step=meta["step"],
        format=fmt,
        key=_key(name),
        help=meta.get("help", ""),
    )


def _categorical_widget(name: str) -> Any:
    meta = FIELD_META[name]
    return st.selectbox(
        meta["label"],
        options=meta["options"],
        index=meta["options"].index(meta["default"]),
        key=_key(name),
        help=meta.get("help", ""),
    )


def _group_fields(fields: list[str], columns: int = 3) -> None:
    grid = st.columns(columns)
    for index, name in enumerate(fields):
        with grid[index % columns]:
            if name in NUMERIC_FIELD_META:
                _numeric_widget(name)
            else:
                _categorical_widget(name)


def derived_preview(values: dict[str, Any]) -> tuple[str, float]:
    try:
        bmi_category = compute_bmi_category(float(values.get("bmi", 0)))
        average_glucose = compute_average_glucose(values)
        return bmi_category, average_glucose
    except Exception:
        return "–", float("nan")


def render_patient_form() -> tuple[bool, dict[str, Any]]:
    initialise_widget_state()

    if st.session_state.get("example_note"):
        st.info(
            f"Loaded {st.session_state['example_note']}. This is a dataset row for "
            "demonstration, not a real patient.",
            icon="ℹ️",
        )

    action_columns = st.columns([1, 1, 1.15])
    with action_columns[0]:
        _example_button("positive", "Load positive sample", "🟢")
    with action_columns[1]:
        _example_button("negative", "Load negative sample", "⚪")
    with action_columns[2]:
        _reset_button()

    preview_values = current_values()
    bmi_category, average_glucose = derived_preview(preview_values)
    st.caption(
        "All 27 inputs are required. Number fields are pre-filled with the "
        "observed dataset median; categorical fields with the dataset mode. "
        f"Derived preview: BMI category = {bmi_category}; average glucose = "
        f"{average_glucose:.2f} mg/dL. Change any field to match the patient."
    )

    submitted = False
    with st.form("patient_assessment_form", clear_on_submit=False, border=True):
        st.markdown(
            '<div class="eyebrow">Patient assessment</div>'
            '<h2 style="margin:0.3rem 0 0.15rem;font-size:1.45rem;">Input record</h2>'
            '<p style="color:var(--muted);font-size:0.83rem;margin:0 0 0.7rem;">'
            "Open a section to adjust values. Sections start collapsed to keep the "
            "form manageable; all values are submitted.</p>",
            unsafe_allow_html=True,
        )
        for group in FIELD_GROUPS:
            with st.expander(
                f"{group['title']}  ·  {len(group['fields'])} fields",
                expanded=group["key"] == "patient",
            ):
                st.caption(group["caption"])
                _group_fields(group["fields"], columns=3)

        st.markdown(
            '<div class="disclaimer" style="margin-top:0.4rem;">'
            "<strong>Before running:</strong> verify the values against the source "
            "record. Predictions are generated by the selected saved pipeline and "
            "are not a diagnosis or treatment recommendation.</div>",
            unsafe_allow_html=True,
        )
        submitted = st.form_submit_button(
            "Run prediction with selected model",
            type="primary",
            width="stretch",
        )

    return submitted, current_values()


def render_derived_summary() -> None:
    values = current_values()
    bmi_category, average_glucose = derived_preview(values)
    st.markdown(
        f"""
        <div class="kpi-strip" style="grid-template-columns:repeat(2,1fr);margin-top:1rem;">
          <div class="kpi"><div class="k">Derived BMI category</div><div class="v">{bmi_category}</div></div>
          <div class="kpi"><div class="k">Derived average glucose</div><div class="v">{average_glucose:.2f} mg/dL</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
