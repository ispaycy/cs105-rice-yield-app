"""Automated tests verifying saved pipeline parity, validation, explanations, and batch CSV logic."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.config import ALL_FEATURES, DEMO_PRESETS
from src.model_service import (
    compute_evaluation_summary,
    compute_what_if_curve,
    explain_prediction,
    extract_reference_profile,
    load_pipeline,
    predict_yield,
)
from src.validation import validate_batch_dataframe, validate_farm_input


@pytest.fixture(scope="module")
def pipeline():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe = load_pipeline()
    assert len(caught) == 0, f"Unexpected warnings on pipeline load: {caught}"
    return pipe


def test_saved_pipeline_matches_notebook_heldout_metrics(pipeline):
    summary = compute_evaluation_summary(pipeline)
    assert summary.dataset_available is True
    assert summary.n_total == 2000
    assert summary.n_train == 1600
    assert summary.n_test == 400
    assert summary.test_mae == pytest.approx(0.3856, abs=1e-3)
    assert summary.test_rmse == pytest.approx(0.4899, abs=1e-3)
    assert summary.test_r2 == pytest.approx(0.7892, abs=1e-3)
    assert summary.mean_signed_error == pytest.approx(-0.011, abs=1e-2)
    top3 = summary.permutation_importance_df["feature"].head(3).tolist()
    assert top3 == ["irrigation", "rice_variety", "typhoons_in_season"]


def test_notebook_verified_example_parity_and_missing_soil_ph(pipeline):
    raw = DEMO_PRESETS["Notebook Verified Case (Missing Soil pH)"]["values"]
    val = validate_farm_input(raw)
    assert val.is_valid is True
    assert len(val.errors) == 0
    assert len(val.imputations) == 1
    assert "Soil pH" in val.imputations[0]

    ref = extract_reference_profile(pipeline)
    exp = explain_prediction(pipeline, val.to_dataframe(), ref)

    # Exact match to notebook Cell 15 outputs
    assert exp.predicted_yield == pytest.approx(3.5802, abs=1e-3)
    sens_map = dict(zip(exp.sensitivity_df["feature"], exp.sensitivity_df["sensitivity"]))
    assert sens_map["rice_variety"] == pytest.approx(-0.6329, abs=1e-3)
    assert sens_map["typhoons_in_season"] == pytest.approx(-0.2688, abs=1e-3)
    assert sens_map["pest_damage_index"] == pytest.approx(0.2050, abs=1e-3)

    # Exact additive tree-path sum identity
    total_contrib = float(exp.additive_df["contribution"].sum())
    assert exp.training_mean_baseline + total_contrib == pytest.approx(
        exp.predicted_yield, abs=1e-6
    )


def test_all_valid_demo_presets_produce_consistent_explanations(pipeline):
    ref = extract_reference_profile(pipeline)
    for name, preset in DEMO_PRESETS.items():
        if "Invalid" in name:
            continue
        val = validate_farm_input(preset["values"])
        assert val.is_valid, f"Expected preset '{name}' to be valid, got {val.errors}"
        exp = explain_prediction(pipeline, val.to_dataframe(), ref)
        assert 0.5 <= exp.predicted_yield <= 8.0
        reconstructed = exp.training_mean_baseline + float(exp.additive_df["contribution"].sum())
        assert reconstructed == pytest.approx(exp.predicted_yield, abs=1e-6)


def test_invalid_demo_preset_rejected_gracefully():
    raw = DEMO_PRESETS["Invalid Input Test (Demo Error Handling)"]["values"]
    val = validate_farm_input(raw)
    assert val.is_valid is False
    assert len(val.errors) >= 5
    joined = " ".join(val.errors)
    assert "Farm Area" in joined
    assert "Seasonal Rainfall" in joined
    assert "Soil pH" in joined
    assert "Pest Damage Index" in joined
    assert "Typhoons in Season" in joined


def test_validation_handles_edge_cases_and_malformed_values():
    base = dict(DEMO_PRESETS["Typical Farm (Training Reference)"]["values"])

    # Blank required field
    missing_rain = dict(base, rainfall_mm=None)
    res = validate_farm_input(missing_rain)
    assert not res.is_valid
    assert any("Seasonal Rainfall" in e for e in res.errors)

    # Non-numeric string
    bad_str = dict(base, avg_temp_c="twenty-eight")
    res = validate_farm_input(bad_str)
    assert not res.is_valid
    assert any("Average Temperature" in e for e in res.errors)

    # Non-finite value
    inf_val = dict(base, farm_area_ha=float("inf"))
    res = validate_farm_input(inf_val)
    assert not res.is_valid
    assert any("finite" in e for e in res.errors)

    # Decimal integer field
    dec_typhoons = dict(base, typhoons_in_season=1.5)
    res = validate_farm_input(dec_typhoons)
    assert not res.is_valid
    assert any("whole number" in e for e in res.errors)

    # Unknown category
    bad_prov = dict(base, province="Cebu")
    res = validate_farm_input(bad_prov)
    assert not res.is_valid
    assert any("Province" in e for e in res.errors)

    # Case-insensitive category normalization & Yes/No mechanized parsing
    loose = dict(base, province=" iloilo ", season="dry", mechanized="Yes")
    res = validate_farm_input(loose)
    assert res.is_valid
    assert res.cleaned_record["province"] == "Iloilo"
    assert res.cleaned_record["season"] == "Dry"
    assert res.cleaned_record["mechanized"] == 1


def test_extrapolation_and_season_warnings():
    base = dict(DEMO_PRESETS["Typical Farm (Training Reference)"]["values"])
    extrap = dict(base, farm_area_ha=15.0, rainfall_mm=1500.0, typhoons_in_season=4)
    res = validate_farm_input(extrap)
    assert res.is_valid is True
    assert len(res.warnings) >= 3
    joined = " ".join(res.warnings)
    assert "Farm Area" in joined
    assert "Dry season" in joined


def test_batch_csv_validation_handles_missing_cols_and_mixed_rows(pipeline):
    # Empty DataFrame
    empty_res = validate_batch_dataframe(pd.DataFrame())
    assert len(empty_res.structural_errors) == 1

    # Missing required columns
    bad_cols_res = validate_batch_dataframe(pd.DataFrame({"province": ["Iloilo"]}))
    assert len(bad_cols_res.structural_errors) == 1
    assert "Missing required column" in bad_cols_res.structural_errors[0]

    # Mixed valid + invalid rows (plus missing optional columns omitted completely)
    valid_row = dict(DEMO_PRESETS["High-Yield Irrigated Hybrid"]["values"])
    valid_row.pop("soil_ph")
    valid_row.pop("fertilizer_kg_per_ha")

    invalid_row = dict(valid_row, province="Cebu", pest_damage_index=2.5)
    df = pd.DataFrame([valid_row, invalid_row])
    batch = validate_batch_dataframe(df)
    assert len(batch.structural_errors) == 0
    assert len(batch.valid_df) == 1
    assert len(batch.invalid_rows) == 1
    assert batch.imputation_count == 2
    preds = predict_yield(pipeline, batch.valid_df)
    assert preds.shape == (1,)
    assert np.isfinite(preds[0])


def test_what_if_curve_runs_cleanly(pipeline):
    val = validate_farm_input(DEMO_PRESETS["Typical Farm (Training Reference)"]["values"])
    curve = compute_what_if_curve(pipeline, val.to_dataframe(), "typhoons_in_season")
    assert len(curve) == 7  # 0..6 inclusive
    assert list(curve.columns) == ["typhoons_in_season", "predicted_yield"]
    # More typhoons should decrease predicted yield overall
    assert curve.iloc[-1]["predicted_yield"] < curve.iloc[0]["predicted_yield"]
