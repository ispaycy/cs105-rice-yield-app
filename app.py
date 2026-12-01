"""Streamlit entry point for the Western Visayas Rice Yield Prediction web app."""

from __future__ import annotations

import streamlit as st

from src.ui_helpers import inject_styles
from views.about_model import render_about_model_page
from views.predictor import render_predictor_page


def main() -> None:
    st.set_page_config(
        page_title="Western Visayas Rice Yield Predictor · CS 105",
        page_icon="🌾",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    predictor_page = st.Page(
        render_predictor_page,
        title="Yield Predictor",
        icon=":material/agriculture:",
        url_path="predictor",
        default=True,
    )
    about_page = st.Page(
        render_about_model_page,
        title="About the Model",
        icon=":material/analytics:",
        url_path="about-model",
    )

    navigation = st.navigation([predictor_page, about_page])

    with st.sidebar:
        st.markdown("### CS 105 · Western Visayas Rice Yield")
        st.markdown(
            '<div class="sidebar-card">'
            "<strong>Model:</strong> Gradient Boosting Regressor<br>"
            "<strong>Artifact:</strong> <code>rice_yield_pipeline.joblib</code><br>"
            "<strong>Held-out Test (n=400):</strong><br>"
            "&bull; MAE: <strong>0.386 tons/ha</strong><br>"
            "&bull; RMSE: <strong>0.490 tons/ha</strong><br>"
            "&bull; R&sup2;: <strong>0.789</strong>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.caption(
            "Educational demonstration using the instructor-provided S2 synthetic dataset. "
            "Not for real agricultural decisions."
        )

    navigation.run()


if __name__ == "__main__":
    main()
