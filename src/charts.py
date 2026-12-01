"""Interactive Plotly chart builders for the Predictor and About the Model pages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import (
    COLOR_ACCENT,
    COLOR_NEGATIVE,
    COLOR_NEUTRAL,
    COLOR_PRIMARY,
    NUMERIC_SPECS,
)

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"


def _apply_clean_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        font=dict(family=FONT_FAMILY, color="#162520", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.85)",
        margin=dict(l=16, r=24, t=46, b=28),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, font_color="#162520"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E5ECE8", zerolinecolor="#B8C7BF")
    fig.update_yaxes(showgrid=True, gridcolor="#E5ECE8", zerolinecolor="#B8C7BF")
    return fig


def make_yield_distribution_chart(
    train_yields: np.ndarray,
    predicted_yield: float,
    median_yield: float,
) -> go.Figure:
    """Histogram of training yields showing where the user's prediction sits."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=train_yields,
            nbinsx=28,
            marker_color="rgba(31, 111, 91, 0.35)",
            marker_line=dict(color=COLOR_PRIMARY, width=0.8),
            name="Training farms (n=1,600)",
            hovertemplate="Yield range: %{x} tons/ha<br>Farms: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=median_yield,
        line_width=2,
        line_dash="dash",
        line_color=COLOR_NEUTRAL,
        annotation_text=f"Training median: {median_yield:.2f}",
        annotation_position="top left",
        annotation_font=dict(size=11, color=COLOR_NEUTRAL),
    )
    fig.add_vline(
        x=predicted_yield,
        line_width=3,
        line_color=COLOR_NEGATIVE,
        annotation_text=f"Predicted: {predicted_yield:.2f} t/ha",
        annotation_position="top right",
        annotation_font=dict(size=12, color=COLOR_NEGATIVE),
    )
    fig.update_layout(
        title=dict(text="Predicted Yield vs. Training Distribution", font=dict(size=15)),
        xaxis_title="Rice Yield (tons/ha)",
        yaxis_title="Number of Training Farms",
        showlegend=False,
    )
    return _apply_clean_layout(fig, height=310)


def make_additive_contribution_chart(
    additive_df: pd.DataFrame,
    baseline: float,
    predicted_yield: float,
) -> go.Figure:
    """Diverging bar chart of exact additive tree-path contributions."""
    # Show all features ordered largest magnitude at top
    plot_df = additive_df.iloc[::-1].copy()
    colors = [
        COLOR_PRIMARY if v >= 0 else COLOR_NEGATIVE for v in plot_df["contribution"]
    ]
    labels = [f"{row['label']}" for _, row in plot_df.iterrows()]
    text_labels = [
        f"{v:+.3f}" if abs(v) >= 0.001 else "0.000" for v in plot_df["contribution"]
    ]

    fig = go.Figure(
        go.Bar(
            x=plot_df["contribution"],
            y=labels,
            orientation="h",
            marker_color=colors,
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            customdata=plot_df[["input_display"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Your input: %{customdata[0]}<br>"
                "Contribution: %{x:+.3f} tons/ha<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_width=1.4, line_color="#2E3F38")
    max_abs = max(float(plot_df["abs_contribution"].max()), 0.15)
    pad = max_abs * 0.28
    fig.update_layout(
        title=dict(
            text=(
                f"Feature Contributions from Training Mean ({baseline:.2f} t/ha) "
                f"→ {predicted_yield:.2f} t/ha"
            ),
            font=dict(size=14),
        ),
        xaxis_title="Contribution to Predicted Yield (tons/ha)",
        yaxis_title="",
        xaxis_range=[-(max_abs + pad), max_abs + pad],
    )
    fig.update_yaxes(showgrid=False)
    return _apply_clean_layout(fig, height=430)


def make_local_sensitivity_chart(
    sensitivity_df: pd.DataFrame,
    reference_pred: float,
    predicted_yield: float,
) -> go.Figure:
    """Diverging bar chart matching notebook Cell 15 local sensitivity vs. typical farm."""
    plot_df = sensitivity_df.iloc[::-1].copy()
    colors = [
        COLOR_PRIMARY if v >= 0 else COLOR_NEGATIVE for v in plot_df["sensitivity"]
    ]
    text_labels = [
        f"{v:+.3f}" if abs(v) >= 0.001 else "0.000" for v in plot_df["sensitivity"]
    ]

    fig = go.Figure(
        go.Bar(
            x=plot_df["sensitivity"],
            y=plot_df["label"],
            orientation="h",
            marker_color=colors,
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            customdata=plot_df[["input_display", "reference_display"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Your input: %{customdata[0]}<br>"
                "Typical farm: %{customdata[1]}<br>"
                "Local sensitivity: %{x:+.3f} tons/ha<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_width=1.4, line_color="#2E3F38")
    max_abs = max(float(plot_df["abs_sensitivity"].max()), 0.15)
    pad = max_abs * 0.28
    fig.update_layout(
        title=dict(
            text=(
                f"One-at-a-Time Sensitivity vs. Typical Farm ({reference_pred:.2f} t/ha) "
                f"| Current: {predicted_yield:.2f} t/ha"
            ),
            font=dict(size=14),
        ),
        xaxis_title="Yield Difference vs. Typical Farm Input (tons/ha)",
        yaxis_title="",
        xaxis_range=[-(max_abs + pad), max_abs + pad],
    )
    fig.update_yaxes(showgrid=False)
    return _apply_clean_layout(fig, height=430)


def make_what_if_chart(
    curve_df: pd.DataFrame,
    feature_name: str,
    current_value: float,
    current_pred: float,
) -> go.Figure:
    """Partial prediction curve showing how one input affects yield for the current farm."""
    spec = NUMERIC_SPECS[feature_name]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve_df[feature_name],
            y=curve_df["predicted_yield"],
            mode="lines+markers" if spec.is_integer else "lines",
            line=dict(color=COLOR_PRIMARY, width=3),
            marker=dict(size=7, color=COLOR_PRIMARY),
            name="Scenario curve",
            hovertemplate=f"{spec.label}: %{{x}} {spec.unit}<br>Predicted yield: %{{y:.2f}} tons/ha<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_value],
            y=[current_pred],
            mode="markers",
            marker=dict(size=13, color=COLOR_NEGATIVE, line=dict(color="white", width=2)),
            name="Your current farm",
            hovertemplate=f"<b>Your farm</b><br>{spec.label}: %{{x}} {spec.unit}<br>Predicted: %{{y:.2f}} tons/ha<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"What-If Exploration: Varying {spec.label} (Other Inputs Held Fixed)",
            font=dict(size=14),
        ),
        xaxis_title=f"{spec.label} ({spec.unit})",
        yaxis_title="Predicted Yield (tons/ha)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_clean_layout(fig, height=320)


def make_cv_comparison_chart(cv_df: pd.DataFrame) -> go.Figure:
    """5-fold CV RMSE comparison chart for candidate regression models."""
    ordered = cv_df.sort_values("CV RMSE (tons/ha)", ascending=False)
    colors = [
        COLOR_PRIMARY if "Gradient Boosting" in m else "#8CA39A"
        for m in ordered["Model"]
    ]
    fig = go.Figure(
        go.Bar(
            x=ordered["CV RMSE (tons/ha)"],
            y=ordered["Model"],
            orientation="h",
            marker_color=colors,
            error_x=dict(type="data", array=ordered["Fold RMSE SD"], color="#2E3F38", thickness=1.5),
            text=[f"{v:.3f}" for v in ordered["CV RMSE (tons/ha)"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>5-fold CV RMSE: %{x:.3f} tons/ha<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="5-Fold Cross-Validation RMSE (Lower Is Better)", font=dict(size=14)),
        xaxis_title="Mean Validation RMSE (tons/ha) ± 1 Fold SD",
        yaxis_title="",
        xaxis_range=[0, float(ordered["CV RMSE (tons/ha)"].max()) * 1.22],
    )
    fig.update_yaxes(showgrid=False)
    return _apply_clean_layout(fig, height=260)


def make_actual_vs_predicted_chart(test_results_df: pd.DataFrame) -> go.Figure:
    """Held-out actual vs. predicted yield scatter plot with diagonal reference."""
    fig = go.Figure()
    season_colors = {"Dry": COLOR_ACCENT, "Wet": COLOR_PRIMARY}
    for season, grp in test_results_df.groupby("season"):
        fig.add_trace(
            go.Scatter(
                x=grp["actual_yield"],
                y=grp["predicted_yield"],
                mode="markers",
                name=f"{season} season (n={len(grp)})",
                marker=dict(
                    size=7,
                    opacity=0.68,
                    color=season_colors.get(season, COLOR_PRIMARY),
                    line=dict(width=0.5, color="white"),
                ),
                customdata=grp[["farm_id", "province", "rice_variety", "irrigation", "residual"]].to_numpy(),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                    "%{customdata[2]} · %{customdata[3]}<br>"
                    "Actual: %{x:.2f} t/ha | Predicted: %{y:.2f} t/ha<br>"
                    "Residual: %{customdata[4]:+.2f} t/ha<extra></extra>"
                ),
            )
        )
    lo = float(min(test_results_df["actual_yield"].min(), test_results_df["predicted_yield"].min())) - 0.2
    hi = float(max(test_results_df["actual_yield"].max(), test_results_df["predicted_yield"].max())) + 0.2
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Perfect prediction (y = x)",
            line=dict(color=COLOR_NEGATIVE, dash="dash", width=2),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=dict(text="Held-Out Test Set: Predicted vs. Actual Yield (n=400)", font=dict(size=14)),
        xaxis_title="Actual Yield (tons/ha)",
        yaxis_title="Predicted Yield (tons/ha)",
        xaxis_range=[lo, hi],
        yaxis_range=[lo, hi],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_clean_layout(fig, height=400)


def make_residual_distribution_chart(test_results_df: pd.DataFrame) -> go.Figure:
    """Histogram of held-out test residuals (actual minus predicted)."""
    fig = go.Figure(
        go.Histogram(
            x=test_results_df["residual"],
            nbinsx=26,
            marker_color="rgba(31, 111, 91, 0.55)",
            marker_line=dict(color=COLOR_PRIMARY, width=0.8),
            hovertemplate="Residual bin: %{x} t/ha<br>Test farms: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0,
        line_width=2,
        line_dash="dash",
        line_color=COLOR_NEGATIVE,
        annotation_text="Zero error",
        annotation_position="top right",
        annotation_font=dict(size=11, color=COLOR_NEGATIVE),
    )
    fig.update_layout(
        title=dict(text="Held-Out Residual Distribution (Actual − Predicted)", font=dict(size=14)),
        xaxis_title="Residual Error (tons/ha)",
        yaxis_title="Number of Test Farms",
        showlegend=False,
    )
    return _apply_clean_layout(fig, height=400)


def make_permutation_importance_chart(perm_df: pd.DataFrame) -> go.Figure:
    """Held-out permutation importance chart matching notebook Cell 13."""
    ordered = perm_df.iloc[::-1].copy()
    fig = go.Figure(
        go.Bar(
            x=ordered["importance_mean"],
            y=ordered["label"],
            orientation="h",
            marker_color=COLOR_PRIMARY,
            error_x=dict(type="data", array=ordered["importance_std"], color="#2E3F38", thickness=1.2),
            text=[f"{v:.3f}" for v in ordered["importance_mean"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Mean RMSE increase: %{x:.4f} tons/ha<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#2E3F38")
    max_val = max(float((ordered["importance_mean"] + ordered["importance_std"]).max()), 0.1)
    fig.update_layout(
        title=dict(text="Held-Out Permutation Importance (10 Repeats)", font=dict(size=14)),
        xaxis_title="Mean Increase in Test RMSE After Shuffling Feature (tons/ha)",
        yaxis_title="",
        xaxis_range=[-0.04, max_val * 1.2],
    )
    fig.update_yaxes(showgrid=False)
    return _apply_clean_layout(fig, height=430)


def make_province_yield_chart(province_yield_df: pd.DataFrame) -> go.Figure:
    """Box plot of synthetic training yields across Western Visayas provinces."""
    medians = province_yield_df.groupby("province")["yield_tons_per_ha"].median().sort_values()
    fig = go.Figure()
    for province in medians.index:
        vals = province_yield_df.loc[province_yield_df["province"] == province, "yield_tons_per_ha"]
        fig.add_trace(
            go.Box(
                y=vals,
                name=province,
                marker_color=COLOR_PRIMARY,
                boxmean=True,
            )
        )
    fig.update_layout(
        title=dict(text="Synthetic Training Yield Distribution by Province", font=dict(size=14)),
        yaxis_title="Yield (tons/ha)",
        xaxis_title="",
        showlegend=False,
    )
    return _apply_clean_layout(fig, height=340)
