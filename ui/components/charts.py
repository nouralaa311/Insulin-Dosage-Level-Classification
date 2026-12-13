"""Plotly chart builders with a consistent dark clinical-AI theme."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from services.prediction_service import FeatureContribution
from utils.config import MODEL_SPECS

PAPER = "rgba(0,0,0,0)"
GRID = "rgba(128,174,230,0.12)"
AXIS = "rgba(142,167,195,0.72)"
TEXT = "#EAF4FF"
MUTED = "#8EA7C3"
CYAN = "#00D9FF"
BLUE = "#287BFF"
VIOLET = "#9C7BFF"
GOOD = "#34D399"
WARN = "#FBBF24"
BAD = "#FB7185"
FONT = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"

PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def _theme(
    fig: go.Figure,
    height: int = 360,
    title: str | None = None,
    showlegend: bool = True,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font={"family": FONT, "color": TEXT, "size": 12},
        title={
            "text": title or "",
            "font": {"family": "Space Grotesk, Inter, sans-serif", "size": 15, "color": TEXT},
            "x": 0.01,
            "xanchor": "left",
        }
        if title
        else None,
        margin=margin or {"l": 20, "r": 18, "t": 46 if title else 16, "b": 18},
        showlegend=showlegend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"size": 10, "color": MUTED},
            "bgcolor": "rgba(0,0,0,0)",
        },
        hoverlabel={
            "bgcolor": "#0B1B2E",
            "bordercolor": "rgba(0,217,255,0.35)",
            "font": {"family": FONT, "color": TEXT, "size": 12},
        },
        hovermode="closest",
    )
    fig.update_xaxes(
        gridcolor=GRID,
        zerolinecolor=GRID,
        linecolor="rgba(128,174,230,0.18)",
        tickfont={"color": MUTED, "size": 10},
        title_font={"color": MUTED, "size": 11},
    )
    fig.update_yaxes(
        gridcolor=GRID,
        zerolinecolor=GRID,
        linecolor="rgba(128,174,230,0.18)",
        tickfont={"color": MUTED, "size": 10},
        title_font={"color": MUTED, "size": 11},
    )
    return fig


def class_donut(distribution: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Pie(
            labels=distribution["Class"],
            values=distribution["Count"],
            hole=0.68,
            marker={
                "colors": ["#1E4E8C", CYAN],
                "line": {"color": "rgba(7,17,31,0.9)", "width": 3},
            },
            textinfo="percent",
            textfont={"color": TEXT, "size": 11},
            hovertemplate="%{label}<br>%{value:,} rows<br>%{percent}<extra></extra>",
        )
    )
    total = int(distribution["Count"].sum())
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:10px;color:{MUTED}'>rows</span>",
        showarrow=False,
        font={"family": "Space Grotesk, Inter", "size": 18, "color": TEXT},
    )
    return _theme(fig, height=300, showlegend=True)


def numeric_distribution(
    df: pd.DataFrame,
    feature: str,
    target_column: str = "insulin_use",
    title: str | None = None,
) -> go.Figure:
    fig = go.Figure()
    colors = {"No": "#2B6CB0", "Yes": CYAN}
    for label in ["No", "Yes"]:
        subset = df[df[target_column] == label][feature].dropna()
        fig.add_trace(
            go.Histogram(
                x=subset,
                name=f"{label} ({len(subset):,})",
                histnorm="percent",
                opacity=0.68 if label == "Yes" else 0.55,
                marker_color=colors[label],
                nbinsx=36,
                hovertemplate="%{x:.1f}<br>%{y:.2f}% of class<extra></extra>",
            )
        )
    fig.update_layout(barmode="overlay")
    return _theme(
        fig,
        height=360,
        title=title or f"{feature} distribution by class",
    )


def categorical_distribution(
    df: pd.DataFrame,
    feature: str,
    target_column: str = "insulin_use",
    title: str | None = None,
) -> go.Figure:
    grouped = (
        df.groupby([feature, target_column]).size().unstack(fill_value=0)
    )
    for label in ["No", "Yes"]:
        if label not in grouped.columns:
            grouped[label] = 0
    grouped = grouped[["No", "Yes"]]
    shares = grouped.div(grouped.sum(axis=1), axis=0) * 100

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=shares.index,
            y=shares["No"],
            name="No",
            marker_color="rgba(43,108,176,0.72)",
            hovertemplate="%{x}<br>%{y:.2f}%<extra>No</extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=shares.index,
            y=shares["Yes"],
            name="Yes",
            marker_color=CYAN,
            hovertemplate="%{x}<br>%{y:.2f}%<extra>Yes</extra>",
        )
    )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Share of rows (%)", range=[0, 100])
    return _theme(
        fig,
        height=350,
        title=title or f"{feature} composition",
    )


def correlation_heatmap(columns: list[str], values: list[list[float]]) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=values,
            x=columns,
            y=columns,
            zmin=-1,
            zmax=1,
            colorscale=[
                [0.0, "#287BFF"],
                [0.48, "#0B1B2E"],
                [0.52, "#0B1B2E"],
                [1.0, CYAN],
            ],
            colorbar={
                "title": {"text": "Pearson r", "font": {"size": 10, "color": MUTED}},
                "tickfont": {"size": 9, "color": MUTED},
                "thickness": 10,
                "len": 0.8,
            },
            hovertemplate="%{y} ↔ %{x}<br>r = %{z:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(tickangle=-45, tickfont={"size": 8})
    fig.update_yaxes(tickfont={"size": 8})
    return _theme(
        fig,
        height=720,
        showlegend=False,
        margin={"l": 10, "r": 10, "t": 20, "b": 20},
    )


def importance_bar(
    values: Mapping[str, float],
    title: str,
    color: str = CYAN,
    labels: Mapping[str, str] | None = None,
    top_n: int = 15,
) -> go.Figure:
    items = sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)[:top_n]
    items = list(reversed(items))
    names = [labels.get(name, name) if labels else name for name, _ in items]
    scores = [value for _, value in items]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=names,
            orientation="h",
            marker={
                "color": color,
                "opacity": 0.88,
                "line": {"color": "rgba(255,255,255,0.12)", "width": 1},
            },
            text=[f"{value:.3f}" for value in scores],
            textposition="outside",
            textfont={"size": 9, "color": MUTED},
            hovertemplate="%{y}<br>%{x:.5f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Importance / score")
    return _theme(
        fig,
        height=max(300, 34 * len(items) + 80),
        title=title,
        showlegend=False,
        margin={"l": 10, "r": 50, "t": 46, "b": 30},
    )


def model_metric_comparison(
    metrics_df: pd.DataFrame,
    metric_name: str,
    highlight_key: str | None = None,
) -> go.Figure:
    ordered = metrics_df.sort_values(metric_name, ascending=True)
    colors = [
        MODEL_SPECS[row.model_key]["color"]
        if row.model_key == highlight_key
        else "rgba(120,150,185,0.34)"
        for row in ordered.itertuples()
    ]
    fig = go.Figure(
        go.Bar(
            x=ordered[metric_name],
            y=ordered["Model"],
            orientation="h",
            marker={"color": colors},
            text=[f"{value:.4f}" for value in ordered[metric_name]],
            textposition="outside",
            textfont={"size": 10, "color": MUTED},
            hovertemplate="%{y}<br>" + metric_name + " = %{x:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title=metric_name, range=[0, max(1.0, float(ordered[metric_name].max()) * 1.12)])
    return _theme(
        fig,
        height=340,
        title=f"Model comparison · {metric_name}",
        showlegend=False,
        margin={"l": 10, "r": 55, "t": 46, "b": 30},
    )


def _curve_figure(
    curves: dict[str, Any],
    selected_key: str | None,
    mode: str,
    title: str,
    x_title: str,
    y_title: str,
) -> go.Figure:
    fig = go.Figure()
    for key, payload in curves.items():
        if "error" in payload:
            continue
        spec = MODEL_SPECS.get(key, {})
        display = spec.get("display", key)
        color = spec.get("color", BLUE)
        selected = key == selected_key
        data = payload[mode]
        if mode == "roc":
            x = data["fpr"]
            y = data["tpr"]
            score = data["auc"]
            hover = "FPR %{x:.3f}<br>TPR %{y:.3f}"
        else:
            x = data["recall"]
            y = data["precision"]
            score = data["ap"]
            hover = "Recall %{x:.3f}<br>Precision %{y:.3f}"
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"{display} ({score:.4f})",
                line={
                    "color": color,
                    "width": 3.2 if selected else 1.25,
                    "dash": "solid" if selected else "dot",
                },
                opacity=1.0 if selected else 0.62,
                hovertemplate=hover + "<extra>" + display + "</extra>",
            )
        )
    if mode == "roc":
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Chance",
                line={"color": "rgba(142,167,195,0.35)", "width": 1, "dash": "dash"},
                hoverinfo="skip",
            )
        )
    fig.update_xaxes(title=x_title, range=[0, 1])
    fig.update_yaxes(title=y_title, range=[0, 1.02])
    return _theme(fig, height=430, title=title)


def roc_curves(curves: dict[str, Any], selected_key: str | None) -> go.Figure:
    return _curve_figure(
        curves, selected_key, "roc", "ROC curves · verified hold-out set", "False positive rate", "True positive rate"
    )


def pr_curves(curves: dict[str, Any], selected_key: str | None) -> go.Figure:
    return _curve_figure(
        curves, selected_key, "pr", "Precision–recall curves · verified hold-out set", "Recall", "Precision"
    )


def confusion_heatmap(
    matrix: list[list[int]],
    model_name: str,
    height: int = 360,
) -> go.Figure:
    labels = ["No", "Yes"]
    values = np.asarray(matrix)
    text = [[f"{int(value):,}" for value in row] for row in values]
    fig = go.Figure(
        go.Heatmap(
            z=values,
            x=[f"Predicted {label}" for label in labels],
            y=[f"Actual {label}" for label in labels],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 18, "color": TEXT},
            colorscale=[
                [0.0, "rgba(10,27,46,0.45)"],
                [0.35, "rgba(40,123,255,0.40)"],
                [1.0, CYAN],
            ],
            showscale=False,
            hovertemplate="%{y} → %{x}<br>%{z:,} rows<extra></extra>",
        )
    )
    fig.update_xaxes(side="bottom")
    fig.update_yaxes(autorange="reversed")
    return _theme(
        fig,
        height=height,
        title=f"{model_name} · confusion matrix",
        showlegend=False,
        margin={"l": 10, "r": 10, "t": 46, "b": 30},
    )


def train_test_comparison(metrics_df: pd.DataFrame, metric_name: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=metrics_df["Model"],
            y=metrics_df[f"Train {metric_name}"],
            name="Train",
            marker_color="rgba(40,123,255,0.55)",
            hovertemplate="%{x}<br>Train %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=metrics_df["Model"],
            y=metrics_df[f"Test {metric_name}"],
            name="Test",
            marker_color=CYAN,
            hovertemplate="%{x}<br>Test %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title=metric_name, range=[0, 1.05])
    fig.update_xaxes(tickangle=-20, tickfont={"size": 9})
    return _theme(
        fig,
        height=390,
        title=f"Train vs test · {metric_name}",
    )


def gap_chart(metrics_df: pd.DataFrame, highlight_key: str | None = None) -> go.Figure:
    ordered = metrics_df.sort_values("PR-AUC Gap", ascending=True)
    colors = [
        BAD if row["PR-AUC Gap"] >= 0.5 else WARN if row["PR-AUC Gap"] >= 0.15 else GOOD
        for _, row in ordered.iterrows()
    ]
    fig = go.Figure(
        go.Bar(
            x=ordered["PR-AUC Gap"],
            y=ordered["Model"],
            orientation="h",
            marker={"color": colors, "opacity": 0.82},
            text=[f"{value:.4f}" for value in ordered["PR-AUC Gap"]],
            textposition="outside",
            textfont={"size": 10, "color": MUTED},
            hovertemplate="%{y}<br>Train − test PR-AUC = %{x:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Train PR-AUC − test PR-AUC")
    return _theme(
        fig,
        height=340,
        title="Overfitting gap · higher is worse",
        showlegend=False,
        margin={"l": 10, "r": 55, "t": 46, "b": 30},
    )


def contribution_bar(contributions: list[FeatureContribution]) -> go.Figure:
    items = list(reversed(contributions))
    labels = [item.label for item in items]
    values = [item.contribution for item in items]
    colors = [GOOD if value >= 0 else BAD for value in values]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colors, "opacity": 0.85},
            text=[f"{value:+.4f}" for value in values],
            textposition="outside",
            textfont={"size": 10, "color": MUTED},
            hovertemplate="%{y}<br>SHAP %{x:+.5f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="rgba(234,244,255,0.25)", line_width=1)
    fig.update_xaxes(title="SHAP contribution toward positive class")
    return _theme(
        fig,
        height=max(320, 36 * len(items) + 80),
        title="Per-patient feature contributions",
        showlegend=False,
        margin={"l": 10, "r": 60, "t": 46, "b": 30},
    )


def category_positive_rates(
    df: pd.DataFrame,
    feature: str,
    target_column: str = "insulin_use",
) -> go.Figure:
    grouped = df.groupby(feature)[target_column].apply(
        lambda series: (series == "Yes").mean() * 100
    )
    grouped = grouped.sort_values(ascending=True)
    fig = go.Figure(
        go.Bar(
            x=grouped.values,
            y=grouped.index,
            orientation="h",
            marker={"color": CYAN, "opacity": 0.8},
            text=[f"{value:.2f}%" for value in grouped.values],
            textposition="outside",
            textfont={"size": 10, "color": MUTED},
            hovertemplate="%{y}<br>%{x:.2f}% positive<extra></extra>",
        )
    )
    fig.update_xaxes(title="Positive rate (%)")
    return _theme(
        fig,
        height=340,
        title=f"Positive rate by {feature}",
        showlegend=False,
        margin={"l": 10, "r": 50, "t": 46, "b": 30},
    )
