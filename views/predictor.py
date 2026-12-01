"""Yield Predictor page: validated input form, prediction output, explanations, and batch CSV."""

from __future__ import annotations

import html
import io
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    make_additive_contribution_chart,
    make_local_sensitivity_chart,
    make_what_if_chart,
    make_yield_distribution_chart,
)
from src.config import (
    ALL_FEATURES,
    ALLOWED_CATEGORIES,
    DEMO_PRESETS,
    FEATURE_LABELS,
    NUMERIC_SPECS,
)
from src.model_service import (
    compute_what_if_curve,
    explain_prediction,
    predict_yield,
)
from src.ui_helpers import (
    get_cached_evaluation,
    get_cached_pipeline,
    get_reference_profile,
    render_disclaimer,
)
from src.validation import validate_batch_dataframe, validate_farm_input

FORM_KEY_PREFIX = "farm_input__"
DEFAULT_PRESET_NAME = "Typical Farm (Training Reference)"


def _state_key(feature: str) -> str:
    return f"{FORM_KEY_PREFIX}{feature}"


def _load_preset_into_state(preset_name: str) -> None:
    """Populate session state keys for all 13 form inputs from a named preset."""
    values = DEMO_PRESETS[preset_name]["values"]
    for feat in ALL_FEATURES:
        val = values[feat]
        if feat == "mechanized":
            st.session_state[_state_key(feat)] = "Yes (1)" if int(val) == 1 else "No (0)"
        elif feat in NUMERIC_SPECS:
            if val is None:
                st.session_state[_state_key(feat)] = None
            elif NUMERIC_SPECS[feat].is_integer:
                st.session_state[_state_key(feat)] = int(val)
            else:
                st.session_state[_state_key(feat)] = float(val)
        else:
            st.session_state[_state_key(feat)] = str(val)
    st.session_state["active_preset_label"] = preset_name
    st.session_state["run_prediction_now"] = True


def _ensure_form_state_initialized() -> None:
    if _state_key("province") not in st.session_state:
        _load_preset_into_state(DEFAULT_PRESET_NAME)


def _on_apply_preset() -> None:
    chosen = st.session_state.get("preset_selector", DEFAULT_PRESET_NAME)
    _load_preset_into_state(chosen)


def _on_reset_typical() -> None:
    st.session_state["preset_selector"] = DEFAULT_PRESET_NAME
    _load_preset_into_state(DEFAULT_PRESET_NAME)


def _collect_current_inputs() -> dict[str, Any]:
    raw: dict[str, Any] = {}
    for feat in ALL_FEATURES:
        val = st.session_state.get(_state_key(feat))
        if feat == "mechanized":
            raw[feat] = 1 if val == "Yes (1)" else 0
        else:
            raw[feat] = val
    return raw


def _build_sample_csv(include_invalid: bool = False) -> str:
    rows = [
        DEMO_PRESETS["Typical Farm (Training Reference)"]["values"],
        DEMO_PRESETS["High-Yield Irrigated Hybrid"]["values"],
        DEMO_PRESETS["Typhoon-Impacted Rainfed Farm"]["values"],
        DEMO_PRESETS["Notebook Verified Case (Missing Soil pH)"]["values"],
    ]
    if include_invalid:
        rows.append(DEMO_PRESETS["Invalid Input Test (Demo Error Handling)"]["values"])
        rows.append(
            {
                "province": "Cebu",
                "season": "Wet",
                "rice_variety": "Hybrid",
                "irrigation": "Irrigated",
                "farm_area_ha": "not_a_number",
                "rainfall_mm": 1200.0,
                "avg_temp_c": 28.0,
                "fertilizer_kg_per_ha": 100.0,
                "soil_ph": 6.0,
                "pest_damage_index": 0.2,
                "typhoons_in_season": 1.5,
                "farmer_experience_yrs": 10,
                "mechanized": 1,
            }
        )
    df = pd.DataFrame(rows, columns=ALL_FEATURES)
    return df.to_csv(index=False)


def _render_driver_cards(top_pos: list[dict[str, Any]], top_neg: list[dict[str, Any]]) -> None:
    col_pos, col_neg = st.columns(2)
    with col_pos:
        items_html = ""
        if top_pos:
            for item in top_pos:
                label = html.escape(str(item["label"]))
                inp = html.escape(str(item["input_display"]))
                val = f"{item['contribution']:+.2f} t/ha"
                items_html += (
                    f'<div class="driver-item">'
                    f'<span class="badge-pos">{val}</span> &mdash; '
                    f"<strong>{label}</strong> ({inp})"
                    f"</div>"
                )
        else:
            items_html = '<div class="driver-item">No inputs meaningfully increased yield above the training average.</div>'
        st.markdown(
            f'<div class="driver-card driver-card-pos">'
            f'<div class="driver-title">Top Positive Contributors (Above 3.70 t/ha Mean)</div>'
            f"{items_html}</div>",
            unsafe_allow_html=True,
        )

    with col_neg:
        items_html = ""
        if top_neg:
            for item in top_neg:
                label = html.escape(str(item["label"]))
                inp = html.escape(str(item["input_display"]))
                val = f"{item['contribution']:+.2f} t/ha"
                items_html += (
                    f'<div class="driver-item">'
                    f'<span class="badge-neg">{val}</span> &mdash; '
                    f"<strong>{label}</strong> ({inp})"
                    f"</div>"
                )
        else:
            items_html = '<div class="driver-item">No inputs meaningfully pulled yield below the training average.</div>'
        st.markdown(
            f'<div class="driver-card driver-card-neg">'
            f'<div class="driver-title">Top Negative Contributors (Below 3.70 t/ha Mean)</div>'
            f"{items_html}</div>",
            unsafe_allow_html=True,
        )


def _render_single_farm_tab(pipeline: Any, eval_summary: Any, ref_profile: dict[str, Any]) -> None:
    _ensure_form_state_initialized()

    # Preset selector bar
    with st.container(border=True):
        st.markdown("##### Quick Demo Scenarios")
        preset_col, btn_col, reset_col = st.columns([3.2, 1.1, 1.0], vertical_alignment="bottom")
        with preset_col:
            selected_preset = st.selectbox(
                "Choose a pre-built farm scenario (or edit any field manually below)",
                options=list(DEMO_PRESETS.keys()),
                key="preset_selector",
            )
        with btn_col:
            st.button(
                "Load Scenario",
                on_click=_on_apply_preset,
                width="stretch",
                icon=":material/play_arrow:",
            )
        with reset_col:
            st.button(
                "Reset",
                on_click=_on_reset_typical,
                width="stretch",
                icon=":material/restart_alt:",
            )
        st.caption(DEMO_PRESETS[selected_preset]["description"])

    # Validated input form
    with st.form("farm_input_form", border=True):
        st.markdown("##### Farm, Weather, and Management Inputs")
        st.caption(
            "All 13 predictors used by the saved Gradient Boosting pipeline. "
            "Fertilizer and Soil pH are optional (leave blank to apply the pipeline's training-median imputer)."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Location & Crop Profile**")
            st.selectbox(
                "Province",
                options=ALLOWED_CATEGORIES["province"],
                key=_state_key("province"),
                help="One of the six Western Visayas provinces represented in the synthetic dataset.",
            )
            st.selectbox(
                "Season",
                options=ALLOWED_CATEGORIES["season"],
                key=_state_key("season"),
                help="Cropping season (Dry or Wet).",
            )
            st.selectbox(
                "Rice Variety",
                options=ALLOWED_CATEGORIES["rice_variety"],
                key=_state_key("rice_variety"),
                help="Seed variety group: Hybrid, Inbred, or Traditional.",
            )
            st.selectbox(
                "Irrigation Type",
                options=ALLOWED_CATEGORIES["irrigation"],
                key=_state_key("irrigation"),
                help="Irrigated or Rainfed water source.",
            )
            st.number_input(
                "Farm Area (ha)",
                min_value=None,
                max_value=None,
                value=None,
                step=0.10,
                format="%.2f",
                placeholder="Required (e.g. 1.35)",
                key=_state_key("farm_area_ha"),
                help="Cultivated area in hectares. Valid: > 0 to 100 ha (training range: 0.20–9.98 ha).",
            )

        with col2:
            st.markdown("**Weather & Soil Conditions**")
            st.number_input(
                "Seasonal Rainfall (mm)",
                min_value=None,
                max_value=None,
                value=None,
                step=25.0,
                format="%.1f",
                placeholder="Required (e.g. 810.0)",
                key=_state_key("rainfall_mm"),
                help="Total seasonal rainfall in mm. Valid: 0–6,000 mm (training: Dry 80–1,107; Wet 397–2,416).",
            )
            st.number_input(
                "Average Temperature (°C)",
                min_value=None,
                max_value=None,
                value=None,
                step=0.1,
                format="%.1f",
                placeholder="Required (e.g. 28.1)",
                key=_state_key("avg_temp_c"),
                help="Mean seasonal air temperature. Valid: 10–45 °C (training range: 25.3–31.4 °C).",
            )
            st.number_input(
                "Soil pH (optional)",
                min_value=None,
                max_value=None,
                value=None,
                step=0.1,
                format="%.2f",
                placeholder="Blank = impute median (5.99)",
                key=_state_key("soil_ph"),
                help="Soil pH on the 0–14 scale (training range: 4.50–7.80). Leave blank to impute 5.99.",
            )
            st.number_input(
                "Typhoons in Season",
                min_value=None,
                max_value=None,
                value=None,
                step=1,
                placeholder="Required integer (e.g. 0)",
                key=_state_key("typhoons_in_season"),
                help="Whole number of typhoons affecting the farm. Valid: 0–20 (training range: 0–6).",
            )

        with col3:
            st.markdown("**Management & Field Conditions**")
            st.number_input(
                "Fertilizer Applied (kg/ha, optional)",
                min_value=None,
                max_value=None,
                value=None,
                step=5.0,
                format="%.1f",
                placeholder="Blank = impute median (90.0)",
                key=_state_key("fertilizer_kg_per_ha"),
                help="Fertilizer per hectare. Valid: 0–1,000 kg/ha (training: 0–185). Leave blank to impute 90.0.",
            )
            st.number_input(
                "Pest Damage Index (0–1)",
                min_value=None,
                max_value=None,
                value=None,
                step=0.02,
                format="%.2f",
                placeholder="Required (0.00 to 1.00)",
                key=_state_key("pest_damage_index"),
                help="Observed pest damage severity from 0.00 (none) to 1.00 (total). Training range: 0.00–0.77.",
            )
            st.number_input(
                "Farmer Experience (years)",
                min_value=None,
                max_value=None,
                value=None,
                step=1,
                placeholder="Required integer (e.g. 22)",
                key=_state_key("farmer_experience_yrs"),
                help="Whole years of farming experience. Valid: 0–80 yrs (training range: 1–44 yrs).",
            )
            st.selectbox(
                "Mechanized Farming",
                options=["No (0)", "Yes (1)"],
                key=_state_key("mechanized"),
                help="Whether mechanized farming equipment was used.",
            )

        submitted = st.form_submit_button(
            "Predict Rice Yield",
            type="primary",
            width="stretch",
            icon=":material/monitoring:",
        )

    if submitted or st.session_state.get("run_prediction_now", False):
        st.session_state["run_prediction_now"] = False
        raw_inputs = _collect_current_inputs()
        val_result = validate_farm_input(raw_inputs)
        st.session_state["last_validation"] = val_result
        st.session_state["last_raw_inputs"] = raw_inputs

    val_result = st.session_state.get("last_validation")
    if val_result is None:
        return

    # Graceful error handling for invalid inputs
    if not val_result.is_valid:
        st.error(
            "**Unable to generate a prediction — please fix the invalid input(s) below:**\n\n"
            + "\n".join(f"- {err}" for err in val_result.errors),
            icon=":material/error:",
        )
        st.info(
            "Tip: Check that required fields are filled with realistic numbers "
            "(for example, positive farm area, non-negative rainfall and typhoons, "
            "soil pH between 0 and 14, and pest damage index between 0 and 1), or click "
            "**Reset** above to restore the typical farm baseline.",
            icon=":material/lightbulb:",
        )
        return

    # Show imputation info & soft extrapolation warnings cleanly
    if val_result.imputations:
        st.info(
            "**Automatic Median Imputation Applied:**\n\n"
            + "\n".join(f"- {note}" for note in val_result.imputations),
            icon=":material/info:",
        )
    if val_result.warnings:
        st.warning(
            "**Extrapolation / Scenario Notice:**\n\n"
            + "\n".join(f"- {warn}" for warn in val_result.warnings),
            icon=":material/warning:",
        )

    # Run saved pipeline & explanations safely
    try:
        input_df = val_result.to_dataframe()
        explanation = explain_prediction(pipeline, input_df, ref_profile)
    except Exception as exc:
        st.error(
            f"An unexpected error occurred while running the saved prediction pipeline: {exc}",
            icon=":material/error:",
        )
        return

    pred_yield = explanation.predicted_yield
    farm_area = float(val_result.cleaned_record["farm_area_ha"])
    est_total_tons = pred_yield * farm_area
    delta_vs_median = pred_yield - eval_summary.train_yield_median
    delta_vs_ref = pred_yield - explanation.reference_profile_prediction
    percentile = float(np.mean(eval_summary.train_yield_values <= pred_yield) * 100.0)

    # Hero predicted yield banner
    st.markdown(
        f'<div class="yield-hero">'
        f'<div class="yield-hero-label">Predicted Seasonal Rice Yield</div>'
        f'<div class="yield-hero-value">{pred_yield:.2f} tons / hectare</div>'
        f'<div class="yield-hero-sub">'
        f'{delta_vs_median:+.2f} tons/ha vs. training median ({eval_summary.train_yield_median:.2f} tons/ha) '
        f"&nbsp;&bull;&nbsp; Held-out synthetic test MAE: {eval_summary.test_mae:.3f} tons/ha"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    kpi1, kpi2, kpi3 = st.columns(3)
    with kpi1:
        st.metric(
            label="Estimated Total Harvest",
            value=f"{est_total_tons:.2f} tons",
            delta=f"Across {farm_area:.2f} ha",
            delta_color="off",
        )
    with kpi2:
        st.metric(
            label="Rank in Training Data",
            value=f"{percentile:.0f}th percentile",
            delta=f"IQR: {eval_summary.train_yield_q25:.2f}–{eval_summary.train_yield_q75:.2f} t/ha",
            delta_color="off",
        )
    with kpi3:
        st.metric(
            label="vs. Typical Farm Profile",
            value=f"{delta_vs_ref:+.2f} tons/ha",
            delta=f"Typical profile: {explanation.reference_profile_prediction:.2f} t/ha",
            delta_color="off",
        )

    # Distribution context chart
    if eval_summary.dataset_available:
        dist_fig = make_yield_distribution_chart(
            eval_summary.train_yield_values,
            pred_yield,
            eval_summary.train_yield_median,
        )
        st.plotly_chart(dist_fig, width="stretch")

    # Explanation section
    st.markdown("### Which Inputs Contributed to This Prediction?")
    _render_driver_cards(explanation.top_positive, explanation.top_negative)
    st.markdown("")

    exp_tab1, exp_tab2 = st.tabs(
        [
            "Additive Feature Contributions (Exact Breakdown)",
            "Typical-Farm Local Sensitivity (Notebook Method)",
        ]
    )

    with exp_tab1:
        sum_contribs = float(explanation.additive_df["contribution"].sum())
        st.caption(
            f"Exact tree-path decomposition from the saved Gradient Boosting model: "
            f"**Training Mean ({explanation.training_mean_baseline:.3f} t/ha)** + "
            f"**Sum of Contributions ({sum_contribs:+.3f} t/ha)** = "
            f"**Predicted Yield ({pred_yield:.3f} t/ha)**."
        )
        add_fig = make_additive_contribution_chart(
            explanation.additive_df,
            explanation.training_mean_baseline,
            pred_yield,
        )
        st.plotly_chart(add_fig, width="stretch")

        display_add = explanation.additive_df[["label", "input_display", "contribution"]].copy()
        display_add.columns = ["Input Feature", "Your Input Value", "Contribution (tons/ha)"]
        display_add["Contribution (tons/ha)"] = display_add["Contribution (tons/ha)"].map(
            lambda v: f"{v:+.3f}"
        )
        st.dataframe(display_add, hide_index=True, width="stretch")

    with exp_tab2:
        st.caption(
            "Matches the local sensitivity analysis in `Western_Visayas_Rice_Yield.ipynb` (Cell 15): "
            "replaces one input at a time with the typical training farm value (medians and modes; "
            f"baseline prediction **{explanation.reference_profile_prediction:.2f} t/ha**) and measures "
            "the change in predicted yield. Features already matching the typical farm show `0.000`."
        )
        sens_fig = make_local_sensitivity_chart(
            explanation.sensitivity_df,
            explanation.reference_profile_prediction,
            pred_yield,
        )
        st.plotly_chart(sens_fig, width="stretch")

        display_sens = explanation.sensitivity_df[
            ["label", "input_display", "reference_display", "sensitivity"]
        ].copy()
        display_sens.columns = [
            "Input Feature",
            "Your Input Value",
            "Typical Farm Value",
            "Local Sensitivity (tons/ha)",
        ]
        display_sens["Local Sensitivity (tons/ha)"] = display_sens[
            "Local Sensitivity (tons/ha)"
        ].map(lambda v: f"{v:+.3f}")
        st.dataframe(display_sens, hide_index=True, width="stretch")

    st.caption(
        "Note: Contributions and sensitivities reflect how this Gradient Boosting model responds to "
        "patterns in the synthetic training dataset. Correlated predictors can share importance, and "
        "these values do not establish real-world causal agronomic effects."
    )

    # Interactive What-If Explorer
    with st.expander("Interactive What-If Sensitivity Explorer", expanded=False):
        what_if_options = [
            "fertilizer_kg_per_ha",
            "soil_ph",
            "pest_damage_index",
            "typhoons_in_season",
            "rainfall_mm",
            "avg_temp_c",
            "farmer_experience_yrs",
            "farm_area_ha",
        ]
        chosen_feat = st.selectbox(
            "Select a numeric input to sweep across its observed training range",
            options=what_if_options,
            format_func=lambda f: f"{FEATURE_LABELS[f]} ({NUMERIC_SPECS[f].unit})",
            key="what_if_feature_selector",
        )
        current_val = val_result.cleaned_record[chosen_feat]
        if current_val is None or (isinstance(current_val, float) and np.isnan(current_val)):
            current_val = float(ref_profile[chosen_feat])
        curve_df = compute_what_if_curve(pipeline, input_df, chosen_feat)
        what_if_fig = make_what_if_chart(curve_df, chosen_feat, float(current_val), pred_yield)
        st.plotly_chart(what_if_fig, width="stretch")


def _render_batch_csv_tab(pipeline: Any) -> None:
    st.markdown("##### Batch Prediction & Graceful CSV Validation")
    st.write(
        "Upload a CSV file containing multiple farm records to validate each row, handle missing "
        "optional columns (`fertilizer_kg_per_ha`, `soil_ph`), report invalid rows cleanly without "
        "crashing, and download predictions in tons per hectare."
    )

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Valid Sample CSV (4 Farms)",
            data=_build_sample_csv(include_invalid=False),
            file_name="sample_farms_valid.csv",
            mime="text/csv",
            width="stretch",
            icon=":material/download:",
        )
    with dl2:
        st.download_button(
            label="Download Mixed Valid + Invalid Test CSV",
            data=_build_sample_csv(include_invalid=True),
            file_name="sample_farms_with_invalid_rows.csv",
            mime="text/csv",
            width="stretch",
            icon=":material/bug_report:",
        )

    uploaded = st.file_uploader(
        "Upload farm records CSV",
        type=["csv"],
        help="Required columns: province, season, rice_variety, irrigation, farm_area_ha, rainfall_mm, avg_temp_c, pest_damage_index, typhoons_in_season, farmer_experience_yrs, mechanized. Optional: fertilizer_kg_per_ha, soil_ph.",
    )
    if uploaded is None:
        return

    try:
        raw_bytes = uploaded.getvalue()
        if not raw_bytes or not raw_bytes.strip():
            st.error("The uploaded file is empty. Please upload a valid CSV with header and data rows.")
            return
        uploaded_df = pd.read_csv(io.BytesIO(raw_bytes))
    except UnicodeDecodeError:
        st.error("Could not decode the uploaded file as UTF-8 text. Please save the CSV in UTF-8 format.")
        return
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV contains no readable columns or rows.")
        return
    except pd.errors.ParserError as exc:
        st.error(f"The uploaded file could not be parsed as a valid CSV: {exc}")
        return
    except Exception as exc:
        st.error(f"Unexpected file reading error: {exc}")
        return

    batch_res = validate_batch_dataframe(uploaded_df)
    if batch_res.structural_errors:
        st.error(
            "**CSV structure validation failed:**\n\n"
            + "\n".join(f"- {e}" for e in batch_res.structural_errors),
            icon=":material/error:",
        )
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Uploaded Rows", len(uploaded_df))
    m2.metric("Valid Rows Predicted", len(batch_res.valid_df))
    m3.metric("Invalid Rows Skipped", len(batch_res.invalid_rows))

    if batch_res.imputation_count > 0:
        st.info(
            f"Applied training-median imputation to {batch_res.imputation_count} blank optional "
            "cell(s) (`fertilizer_kg_per_ha` / `soil_ph`)."
        )

    if batch_res.invalid_rows:
        st.error(
            f"{len(batch_res.invalid_rows)} row(s) failed validation and were excluded from prediction:"
        )
        st.dataframe(pd.DataFrame(batch_res.invalid_rows), hide_index=True, width="stretch")

    if batch_res.row_warnings:
        st.warning(
            f"{len(batch_res.row_warnings)} valid row(s) have values outside the observed synthetic training range:"
        )
        st.dataframe(pd.DataFrame(batch_res.row_warnings), hide_index=True, width="stretch")

    if not batch_res.valid_df.empty:
        preds = predict_yield(pipeline, batch_res.valid_df)
        out_df = batch_res.valid_df.copy()
        out_df.insert(0, "source_row", [i + 1 for i in batch_res.valid_row_indices])
        out_df["predicted_yield_tons_per_ha"] = np.round(preds, 3)
        out_df["est_total_harvest_tons"] = np.round(
            preds * out_df["farm_area_ha"].astype(float), 3
        )
        st.success(f"Generated predictions for {len(out_df)} valid farm record(s).")
        st.dataframe(out_df, hide_index=True, width="stretch")
        st.download_button(
            label="Download Predictions CSV",
            data=out_df.to_csv(index=False),
            file_name="western_visayas_rice_yield_predictions.csv",
            mime="text/csv",
            type="primary",
            icon=":material/download:",
        )


def render_predictor_page() -> None:
    """Main entry point for the Yield Predictor page."""
    st.title("Western Visayas Rice Yield Predictor")
    st.caption(
        "CS 105 Machine Learning Regression Demo · Powered by the saved scikit-learn Gradient Boosting pipeline"
    )
    render_disclaimer()

    try:
        pipeline, _ = get_cached_pipeline()
        eval_summary = get_cached_evaluation(pipeline)
        ref_profile = get_reference_profile(pipeline)
    except Exception as exc:
        st.error(
            f"Could not initialize the saved model pipeline (`rice_yield_pipeline.joblib`): {exc}\n\n"
            "Ensure `scikit-learn==1.8.0` is installed and the artifact exists in `Artifacts/rice_yield_pipeline.joblib`."
        )
        return

    tab_single, tab_batch = st.tabs(
        ["Single-Farm Predictor", "Batch CSV Prediction"]
    )
    with tab_single:
        _render_single_farm_tab(pipeline, eval_summary, ref_profile)
    with tab_batch:
        _render_batch_csv_tab(pipeline)
