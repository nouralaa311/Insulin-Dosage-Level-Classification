"""HTML card components used by the application pages."""

from __future__ import annotations

from typing import Any, Iterable

import streamlit as st

from services.model_loader import LoadedModel, ModelRegistry
from services.prediction_service import FeatureContribution, PredictionResult
from utils.helpers import esc, metric, pct

NO_MODEL_HTML = (
    '<div class="empty-state"><div class="icon">◇</div>'
    "<h3>No compatible model is available</h3>"
    "<p>The saved artifacts could not be loaded or validated. "
    "Open the About page for the exact loading report.</p></div>"
)


def model_card(loaded: LoadedModel, selected: bool = False) -> str:
    test = loaded.metrics
    classes = "model-card selected" if selected else "model-card"
    return (
        f'<div class="{classes}">'
        f'<div class="top">'
        f'<div class="name">{esc(loaded.display)}</div>'
        f'<div class="rank">#{loaded.rank_pr_auc} PR-AUC</div>'
        f'</div>'
        f'<div class="metrics">'
        f'<div><div class="mv">{metric(test.get("pr_auc"))}</div><div class="mk">PR-AUC</div></div>'
        f'<div><div class="mv">{metric(test.get("roc_auc"))}</div><div class="mk">ROC-AUC</div></div>'
        f'<div><div class="mv">{metric(test.get("f1"))}</div><div class="mk">F1</div></div>'
        f'</div>'
        f'</div>'
    )


def model_grid(registry: ModelRegistry, selected_key: str | None) -> None:
    cards = "".join(
        model_card(registry.available[key], selected=(key == selected_key))
        for key in registry.available_keys
    )
    if not cards:
        st.markdown(NO_MODEL_HTML, unsafe_allow_html=True)
        return
    st.markdown(f'<div class="model-card-grid">{cards}</div>', unsafe_allow_html=True)


def insight_card(insight: dict[str, Any]) -> None:
    tone = insight.get("tone", "info")
    evidence = insight.get("evidence")
    evidence_html = (
        f'<div class="insight-evidence">{esc(evidence)}</div>' if evidence else ""
    )
    st.markdown(
        f"""
        <div class="insight-card {esc(tone)}">
          <div class="insight-head">
            <span class="dot"></span>
            <span class="insight-title">{esc(insight.get('title', ''))}</span>
            <span class="insight-cat">{esc(insight.get('category', ''))}</span>
          </div>
          <div class="insight-body">{esc(insight.get('body', ''))}</div>
          {evidence_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_grid(insights: Iterable[dict[str, Any]], per_row: int = 2) -> None:
    insights = list(insights)
    if not insights:
        return
    for index in range(0, len(insights), per_row):
        columns = st.columns(per_row)
        for column, insight in zip(columns, insights[index : index + per_row]):
            with column:
                insight_card(insight)


def result_card(result: PredictionResult, loaded: LoadedModel) -> None:
    test = loaded.metrics
    tone = "positive" if result.is_positive else "negative"
    verdict = "Insulin-use pattern detected" if result.is_positive else "Insulin-use pattern not detected"
    score_pct = max(0.0, min(100.0, result.positive_probability * 100))
    st.markdown(
        f"""
        <div class="result-card {tone}">
          <div class="result-top">
            <div>
              <div class="result-kicker">Predicted class · {esc(result.model_display)}</div>
              <div class="result-class">{esc(result.label.upper())}</div>
              <div class="result-sub">
                {esc(verdict)}. The saved pipeline produced a positive-class score of
                <strong>{result.positive_probability:.4f}</strong> at the model's default
                0.5 threshold.
              </div>
            </div>
            <div class="result-badge">{'class 1 · yes' if result.is_positive else 'class 0 · no'}</div>
          </div>
          <div class="score-row">
            <span>Positive-class model score</span>
            <strong>{pct(result.positive_probability, 2)}</strong>
          </div>
          <div class="score-track"><div class="score-fill" style="width:{score_pct:.1f}%"></div></div>
          <div class="result-grid">
            <div class="result-stat"><div class="k">Active model</div><div class="v">{esc(result.model_display)}</div></div>
            <div class="result-stat"><div class="k">Test PR-AUC</div><div class="v">{metric(test.get('pr_auc'))}</div></div>
            <div class="result-stat"><div class="k">Test ROC-AUC</div><div class="v">{metric(test.get('roc_auc'))}</div></div>
            <div class="result-stat"><div class="k">Decision threshold</div><div class="v">{result.threshold:.2f}</div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "The displayed score is the model's raw positive-class output. "
        "It has not been calibrated as a clinical probability; only the class "
        "decision at the 0.5 threshold is being shown."
    )


def contribution_summary(contributions: list[FeatureContribution]) -> None:
    if not contributions:
        return
    rows = "".join(
        (
            f'<div style="display:flex;justify-content:space-between;gap:1rem;padding:0.42rem 0;'
            f'border-bottom:1px solid var(--line);">'
            f'<span style="color:var(--muted);font-size:0.78rem;">{esc(item.label)}</span>'
            f'<span style="font-family:var(--font-mono);font-size:0.72rem;'
            f'color:{"#5BE7B5" if item.contribution >= 0 else "#FF8EA3"};">'
            f'{item.value} · {item.contribution:+.4f}'
            f'</span>'
            f'</div>'
        )
        for item in contributions
    )
    st.markdown(f"<div>{rows}</div>", unsafe_allow_html=True)


def metric_tiles(loaded: LoadedModel) -> None:
    test = loaded.metrics
    st.markdown(
        f"""
        <div class="metric-grid three" style="margin-top:0.4rem;">
          <div class="metric-card"><div class="label">Test PR-AUC</div>
            <div class="value cyan">{metric(test.get('pr_auc'))}</div>
            <div class="sub">Primary selection metric under severe imbalance.</div><div class="spark"></div></div>
          <div class="metric-card"><div class="label">Test ROC-AUC</div>
            <div class="value blue">{metric(test.get('roc_auc'))}</div>
            <div class="sub">Ranking performance across all thresholds.</div><div class="spark"></div></div>
          <div class="metric-card"><div class="label">Test F1</div>
            <div class="value violet">{metric(test.get('f1'))}</div>
            <div class="sub">Precision/recall balance at the 0.5 threshold.</div><div class="spark"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
