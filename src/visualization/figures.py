"""Reusable Plotly figures for reports and the dashboard."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def temporal_mae_figure(metrics: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of test MAE by model and protocol."""
    figure = px.bar(
        metrics,
        x="Model",
        y="Test MAE",
        color="Protocol",
        barmode="group",
        title="Forward temporal generalization by model and protocol",
    )
    figure.update_layout(template="plotly_white", xaxis_tickangle=-30)
    return figure


def rpd_figure(metrics: pd.DataFrame) -> go.Figure:
    """Line chart of relative performance degradation by test year."""
    figure = px.line(
        metrics,
        x="Test year",
        y="RPD",
        color="Model",
        markers=True,
        title="Relative performance degradation (RPD)",
    )
    figure.add_hline(y=0, line_dash="dot", line_color="#64748b")
    figure.update_layout(template="plotly_white")
    return figure


def subgroup_figure(table: pd.DataFrame, grouping: str, overall_mae: Optional[float] = None) -> go.Figure:
    figure = px.bar(
        table,
        x="Group",
        y="MAE",
        color="Group",
        title=f"MAE by {grouping}",
    )
    if overall_mae is not None:
        figure.add_hline(
            y=overall_mae,
            line_dash="dot",
            annotation_text="overall MAE",
            line_color="#475569",
        )
    figure.update_layout(template="plotly_white", showlegend=False, xaxis_tickangle=-30)
    return figure


def shift_figure(features: pd.DataFrame, pair_name: str) -> go.Figure:
    figure = px.bar(
        features.head(15),
        x="psi",
        y="feature",
        orientation="h",
        color="severity",
        color_discrete_map={
            "Negligible": "#059669",
            "Moderate": "#d97706",
            "Significant": "#dc2626",
        },
        title=f"Largest feature shifts: {pair_name}",
    )
    figure.update_layout(template="plotly_white", yaxis={"autorange": "reversed"})
    return figure


def ablation_figure(conditions: pd.DataFrame) -> go.Figure:
    figure = px.bar(
        conditions,
        x="Condition",
        y="Worst-group MAE",
        color="Condition",
        title="Ablation: worst-group MAE by condition",
    )
    figure.update_layout(template="plotly_white", showlegend=False, xaxis_tickangle=-30)
    return figure
