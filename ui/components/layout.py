"""Reusable page-level layout and presentation components."""

from __future__ import annotations

from typing import Any, Iterable

import streamlit as st

from utils.config import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    DATASET_STATS,
    DISCLAIMER,
    STYLES_PATH,
)
from utils.helpers import esc, hero_background, pct


def inject_css() -> None:
    if not STYLES_PATH.exists():
        return
    css = STYLES_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def section_header(kicker: str, title: str, description: str | None = None) -> None:
    description_html = f"<p>{esc(description)}</p>" if description else ""
    st.markdown(
        f"""
        <div class="section-head">
          <div>
            <div class="section-kicker">{esc(kicker)}</div>
            <h2>{esc(title)}</h2>
          </div>
          {description_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_intro(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div style="margin:0.2rem 0 1.1rem;animation:fadeUp 450ms ease both;">
          <div class="eyebrow">{esc(eyebrow)}</div>
          <h1 style="font-size:clamp(1.9rem,3.4vw,2.8rem);margin:0.45rem 0 0.45rem;">{esc(title)}</h1>
          <p style="color:var(--muted);max-width:880px;line-height:1.65;font-size:0.95rem;margin:0;">{esc(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(active_model_name: str = "Tuned XGBoost", active_pr_auc: float = 0.2933) -> None:
    background = hero_background()
    art_style = (
        f"background-image:url('{background}');background-size:cover;"
        "background-position:72% center;"
        if background
        else "background:linear-gradient(135deg,#0A2A44,#07111F);"
    )
    st.markdown(
        f"""
        <div class="hero-shell">
          <div class="hero-copy">
            <div class="eyebrow">Clinical AI · binary classification</div>
            <h1>Insulin use<br><span class="accent">classification.</span></h1>
            <p class="lead">
              A premium research interface for a severely imbalanced
              <strong>Yes / No</strong> insulin-usage classifier. Six original
              saved pipelines, one active inference engine, and a transparent
              view of every metric that matters.
            </p>
            <div class="hero-pills">
              <span class="pill"><strong>{DATASET_STATS['rows']:,}</strong> records</span>
              <span class="pill"><strong>{DATASET_STATS['features']}</strong> model features</span>
              <span class="pill"><strong>6</strong> saved models</span>
              <span class="pill"><strong>{pct(DATASET_STATS['positive_rate'], 2)}</strong> positive rate</span>
            </div>
          </div>
          <div class="hero-art" style="{art_style}">
            <div class="hero-live">
              <div>
                <div class="live-label">Active inference</div>
                <div class="live-value">{esc(active_model_name)} <span>· PR-AUC {active_pr_auc:.4f}</span></div>
              </div>
              <div class="status-dot">models ready</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_grid(items: Iterable[dict[str, Any]], columns: int = 4) -> None:
    items = list(items)
    cards = "".join(
        (
            f'<div class="metric-card">'
            f'<div class="label">{esc(item.get("label", ""))}</div>'
            f'<div class="value {esc(item.get("tone", "cyan"))}">{esc(item.get("value", "–"))}</div>'
            f'<div class="sub">{esc(item.get("sub", ""))}</div>'
            f'<div class="spark"></div>'
            f'</div>'
        )
        for item in items
    )
    extra_class = " three" if columns == 3 else ""
    st.markdown(
        f'<div class="metric-grid{extra_class}">{cards}</div>',
        unsafe_allow_html=True,
    )


def kpi_strip(items: Iterable[tuple[str, str]]) -> None:
    cards = "".join(
        f'<div class="kpi"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>'
        for k, v in items
    )
    st.markdown(f'<div class="kpi-strip">{cards}</div>', unsafe_allow_html=True)


def glass_card(title: str, body: str, eyebrow: str | None = None) -> None:
    kicker = f'<div class="eyebrow">{esc(eyebrow)}</div>' if eyebrow else ""
    st.markdown(
        f'<div class="glass-card">{kicker}<h3>{esc(title)}</h3><p>{esc(body)}</p></div>',
        unsafe_allow_html=True,
    )


def disclaimer(text: str | None = None) -> None:
    st.markdown(
        f'<div class="disclaimer"><strong>Research use only.</strong> {esc(text or DISCLAIMER)}</div>',
        unsafe_allow_html=True,
    )


def empty_state(icon: str, title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state">
          <div class="icon">{esc(icon)}</div>
          <h3>{esc(title)}</h3>
          <p>{esc(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        f"""
        <div style="margin-top:2.5rem;padding-top:1rem;border-top:1px solid var(--line);
                    display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;
                    color:var(--muted-2);font-size:0.66rem;font-family:var(--font-mono);">
          <span>{esc(APP_NAME)} · v{esc(APP_VERSION)}</span>
          <span>{esc(APP_TAGLINE)}</span>
          <span>Not a medical device · not clinical advice</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
