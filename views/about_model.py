"""About the Model page: dataset source, model selection, held-out test results, and limitations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import (
    make_actual_vs_predicted_chart,
    make_cv_comparison_chart,
    make_permutation_importance_chart,
    make_province_yield_chart,
    make_residual_distribution_chart,
)
from src.config import CV_COMPARISON_RESULTS, DISCLAIMER_EXTENDED
from src.ui_helpers import (
    get_cached_evaluation,
    get_cached_pipeline,
    render_disclaimer,
)


def render_about_model_page() -> None:
    """Render the About the Model documentation and live held-out evaluation page."""
    st.title("About the Model")
    st.caption(
        "Dataset source, pipeline architecture, cross-validation selection, held-out test results, and responsible-use limitations"
    )
    render_disclaimer()

    try:
        pipeline, model_filename = get_cached_pipeline()
        eval_summary = get_cached_evaluation(pipeline)
    except Exception as exc:
        st.error(f"Could not load model evaluation details: {exc}")
        return

    # 1. Dataset Source & Overview
    st.markdown("## 1. Dataset Source & Overview")
    st.markdown(
        """
        - **Dataset file:** `S2_rice_yield_western_visayas.csv` (instructor-provided **CS 105 S2 synthetic dataset**)
        - **Geographic scope:** 6 provinces in Western Visayas (Region VI, Philippines) — *Aklan, Antique, Capiz, Guimaras, Iloilo, and Negros Occidental*
        - **Target variable:** `yield_tons_per_ha` — continuous seasonal rice yield in **tons per hectare**
        - **Predictors retained (13):** 4 categorical features (`province`, `season`, `rice_variety`, `irrigation`) and 9 numeric features (`farm_area_ha`, `rainfall_mm`, `avg_temp_c`, `fertilizer_kg_per_ha`, `soil_ph`, `pest_damage_index`, `typhoons_in_season`, `farmer_experience_yrs`, `mechanized`). The row identifier `farm_id` is excluded from modeling.
        - **Data quality & split:** `2,000` unique farm records (`0` exact duplicates), `60` missing values (`3.0%`) each in `fertilizer_kg_per_ha` and `soil_ph`, split into **80% training (1,600 farms)** and **20% held-out test (400 farms)** with `random_state=42`.
        """
    )

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Synthetic Farms", f"{eval_summary.n_total:,}")
    d2.metric("Training Split (80%)", f"{eval_summary.n_train:,}")
    d3.metric("Held-Out Test Split (20%)", f"{eval_summary.n_test:,}")
    d4.metric(
        "Training Median Yield",
        f"{eval_summary.train_yield_median:.2f} t/ha",
        delta=f"IQR: {eval_summary.train_yield_q25:.2f}–{eval_summary.train_yield_q75:.2f}",
        delta_color="off",
    )

    if eval_summary.dataset_available and not eval_summary.province_yield_df.empty:
        st.plotly_chart(
            make_province_yield_chart(eval_summary.province_yield_df),
            width="stretch",
        )
        st.caption(
            "Province comparisons above are unadjusted training-set distributions combining differences in "
            "irrigation, rice variety, rainfall, and weather conditions."
        )

    if not eval_summary.feature_schema_df.empty:
        with st.expander("View All 13 Input Features, Training Ranges, and Missing Counts", expanded=False):
            st.dataframe(eval_summary.feature_schema_df, hide_index=True, width="stretch")

    # 2. Preprocessing Pipeline & Model Selection
    st.markdown("## 2. Preprocessing Pipeline & Model Selection")
    st.markdown(
        f"""
        The deployed artifact (`Artifacts/{model_filename}`) is a single fold-safe scikit-learn `Pipeline` exported with `joblib` (`scikit-learn==1.8.0`):

        1. **Numeric preprocessing (`ColumnTransformer` → `numeric`):** Median imputation (`SimpleImputer(strategy="median")`) followed by standardization (`StandardScaler`).
        2. **Categorical preprocessing (`ColumnTransformer` → `categorical`):** Most-frequent imputation (`SimpleImputer(strategy="most_frequent")`) followed by one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`).
        3. **Selected estimator (`model`):** `GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=2, random_state=42)` — selected via 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) by lowest mean validation RMSE.
        """
    )

    cv_df = pd.DataFrame(CV_COMPARISON_RESULTS)
    cv_col1, cv_col2 = st.columns([1.15, 1.0])
    with cv_col1:
        st.plotly_chart(make_cv_comparison_chart(cv_df), width="stretch")
    with cv_col2:
        st.markdown("**5-Fold Cross-Validation Summary (Training Set, n = 1,600)**")
        st.dataframe(cv_df, hide_index=True, width="stretch")
        st.caption(
            "Gradient Boosting achieved the lowest mean CV RMSE (0.477 tons/ha), outperforming both "
            "Random Forest (0.553 tons/ha) and the Linear Regression baseline (0.560 tons/ha)."
        )

    # 3. Held-Out Test Results
    st.markdown("## 3. Held-Out Test Set Performance (n = 400)")
    st.write(
        "After hyperparameter tuning on the 1,600 training records, the saved pipeline was evaluated once "
        "on the untouched 400-farm held-out test set. Metrics below are verified directly against the loaded pipeline."
    )

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Test MAE", f"{eval_summary.test_mae:.3f} t/ha", help="Mean Absolute Error on the 400 held-out test farms.")
    t2.metric("Test RMSE", f"{eval_summary.test_rmse:.3f} t/ha", help="Root Mean Squared Error (penalizes larger errors more heavily).")
    t3.metric("Test R²", f"{eval_summary.test_r2:.3f}", help="Proportion of held-out yield variance explained by the model.")
    t4.metric(
        "Mean Signed Error",
        f"{eval_summary.mean_signed_error:+.3f} t/ha",
        help="Average (Actual − Predicted); near zero indicates minimal overall bias.",
    )

    if eval_summary.dataset_available and not eval_summary.test_results_df.empty:
        p1, p2 = st.columns(2)
        with p1:
            st.plotly_chart(
                make_actual_vs_predicted_chart(eval_summary.test_results_df),
                width="stretch",
            )
        with p2:
            st.plotly_chart(
                make_residual_distribution_chart(eval_summary.test_results_df),
                width="stretch",
            )

    b1, b2 = st.columns(2)
    with b1:
        st.markdown("##### Held-Out Error by Season")
        st.dataframe(eval_summary.season_metrics_df, hide_index=True, width="stretch")
    with b2:
        if not eval_summary.province_metrics_df.empty:
            st.markdown("##### Held-Out Error by Province")
            st.dataframe(eval_summary.province_metrics_df, hide_index=True, width="stretch")

    # 4. Global Feature Importance
    st.markdown("## 4. Global Feature Importance (Held-Out Permutation Importance)")
    if eval_summary.dataset_available and not eval_summary.permutation_importance_df.empty:
        top3 = eval_summary.permutation_importance_df["label"].head(3).tolist()
        st.write(
            f"Shuffling each predictor across 10 repeats on the 400 held-out test farms shows that "
            f"**{top3[0]}**, **{top3[1]}**, and **{top3[2]}** have the largest impact on held-out RMSE."
        )
        st.plotly_chart(
            make_permutation_importance_chart(eval_summary.permutation_importance_df),
            width="stretch",
        )
        st.caption(
            "Permutation importance is a global explanation of how much the fitted model relies on each predictor "
            "on held-out data. Correlated inputs can share importance, and rankings do not identify causal effects."
        )

    # 5. Limitations, Assumptions & Educational-Use Disclaimer
    st.markdown("## 5. Scope, Assumptions & Responsible-Use Disclaimer")
    st.warning(DISCLAIMER_EXTENDED, icon=":material/warning:")
    st.markdown(
        """
        **Key modeling assumptions and limitations to keep in mind:**
        - **End-of-season scenario inputs:** Predictors such as total seasonal rainfall, observed pest damage index, and typhoon counts are only fully known at the end of a season. For pre-harvest exploration, users supply them as hypothetical *"what-if"* scenario assumptions.
        - **Tree-model extrapolation limits:** Gradient Boosting splits on observed training thresholds. Inputs outside the synthetic training ranges (flagged automatically by the app's validator) flatten rather than extrapolate linearly.
        - **Synthetic data provenance:** Province, variety, and seasonal relationships reflect the synthetic data generator used for CS 105 rather than official Philippine Statistics Authority (PSA) or PhilRice field surveys.
        - **Not for operational farming decisions:** Real-world deployment would require independent, multi-year regional field data, domain expert review, and external geographic/temporal validation.
        """
    )
