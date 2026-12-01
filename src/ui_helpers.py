"""Shared Streamlit caching, styling, and disclaimer helpers."""

from __future__ import annotations

import streamlit as st
from sklearn.pipeline import Pipeline

from src.model_service import (
    EvaluationSummary,
    compute_evaluation_summary,
    extract_reference_profile,
    load_pipeline,
    resolve_model_path,
)


CUSTOM_CSS = """
<style>
/* Clean top spacing and readable max width */
.block-container {
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
}

/* Disclaimer banner */
.disclaimer-banner {
    background-color: #FFF8E7;
    border: 1px solid #F2D399;
    border-left: 5px solid #D97706;
    border-radius: 8px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 1.15rem;
    color: #3D2B07;
    font-size: 0.92rem;
    line-height: 1.48;
}

/* Prediction hero card */
.yield-hero {
    background: linear-gradient(135deg, #165948 0%, #1F6F5B 60%, #2B856E 100%);
    color: #FFFFFF;
    border-radius: 12px;
    padding: 1.35rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 14px rgba(22, 89, 72, 0.14);
}
.yield-hero-label {
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.88;
    margin-bottom: 0.25rem;
}
.yield-hero-value {
    font-size: 2.55rem;
    font-weight: 700;
    line-height: 1.1;
    margin-bottom: 0.35rem;
}
.yield-hero-sub {
    font-size: 0.92rem;
    opacity: 0.92;
}

/* Soft info cards */
.driver-card {
    background-color: #FFFFFF;
    border: 1px solid #DCE6E0;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    height: 100%;
}
.driver-card-pos {
    border-top: 4px solid #1F6F5B;
}
.driver-card-neg {
    border-top: 4px solid #B8502A;
}
.driver-title {
    font-weight: 600;
    font-size: 0.95rem;
    margin-bottom: 0.5rem;
    color: #162520;
}
.driver-item {
    font-size: 0.90rem;
    margin-bottom: 0.35rem;
    color: #2B3D36;
}
.badge-pos {
    color: #165948;
    font-weight: 700;
}
.badge-neg {
    color: #9E3D1C;
    font-weight: 700;
}

/* Subtle metric card polish */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE6E0;
    border-radius: 10px;
    padding: 0.8rem 1rem;
}

/* Sidebar badge */
.sidebar-card {
    background-color: #FFFFFF;
    border: 1px solid #D5E2DA;
    border-radius: 8px;
    padding: 0.75rem 0.85rem;
    font-size: 0.83rem;
    line-height: 1.45;
    color: #2B3D36;
}
</style>
"""


def inject_styles() -> None:
    """Inject consistent custom CSS."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_disclaimer() -> None:
    """Display the prominent synthetic-data educational-use disclaimer."""
    st.markdown(
        '<div class="disclaimer-banner">'
        "<strong>Educational Use Only (Synthetic Data):</strong> This application uses a regression "
        "model trained on the instructor-provided <code>S2_rice_yield_western_visayas.csv</code> "
        "synthetic dataset for CS 105. Predictions are for classroom demonstration and scenario "
        "exploration only and must <strong>not</strong> be used for real-world farming, financial, "
        "or agricultural policy decisions."
        "</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading saved rice yield pipeline...")
def get_cached_pipeline() -> tuple[Pipeline, str]:
    """Load and cache the serialized joblib pipeline once per process."""
    model_path = resolve_model_path()
    pipeline = load_pipeline(model_path)
    return pipeline, str(model_path.name)


@st.cache_data(show_spinner="Computing held-out evaluation metrics...")
def get_cached_evaluation(_pipeline: Pipeline) -> EvaluationSummary:
    """Cache dataset statistics, held-out test metrics, and permutation importance."""
    return compute_evaluation_summary(_pipeline)


def get_reference_profile(pipeline: Pipeline) -> dict:
    """Return the exact training-set reference profile stored inside the saved pipeline."""
    return extract_reference_profile(pipeline)
