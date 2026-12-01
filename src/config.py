"""Schema definitions, metadata, validation bounds, and demo presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


TARGET_COLUMN = "yield_tons_per_ha"
ID_COLUMN = "farm_id"

CATEGORICAL_FEATURES: list[str] = [
    "province",
    "season",
    "rice_variety",
    "irrigation",
]

NUMERIC_FEATURES: list[str] = [
    "farm_area_ha",
    "rainfall_mm",
    "avg_temp_c",
    "fertilizer_kg_per_ha",
    "soil_ph",
    "pest_damage_index",
    "typhoons_in_season",
    "farmer_experience_yrs",
    "mechanized",
]

ALL_FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

OPTIONAL_NUMERIC_FEATURES: set[str] = {"fertilizer_kg_per_ha", "soil_ph"}
INTEGER_FEATURES: set[str] = {"typhoons_in_season", "farmer_experience_yrs", "mechanized"}

ALLOWED_CATEGORIES: dict[str, list[str]] = {
    "province": [
        "Aklan",
        "Antique",
        "Capiz",
        "Guimaras",
        "Iloilo",
        "Negros Occidental",
    ],
    "season": ["Dry", "Wet"],
    "rice_variety": ["Hybrid", "Inbred", "Traditional"],
    "irrigation": ["Irrigated", "Rainfed"],
}


@dataclass(frozen=True)
class NumericFeatureSpec:
    name: str
    label: str
    unit: str
    description: str
    hard_min: float
    hard_max: float
    train_min: float
    train_max: float
    train_median: float
    step: float
    is_integer: bool = False
    allow_missing: bool = False
    strict_gt_min: bool = False


NUMERIC_SPECS: dict[str, NumericFeatureSpec] = {
    "farm_area_ha": NumericFeatureSpec(
        name="farm_area_ha",
        label="Farm Area",
        unit="ha",
        description="Cultivated rice farm area in hectares.",
        hard_min=0.0,
        hard_max=100.0,
        train_min=0.20,
        train_max=9.98,
        train_median=1.35,
        step=0.10,
        strict_gt_min=True,
    ),
    "rainfall_mm": NumericFeatureSpec(
        name="rainfall_mm",
        label="Seasonal Rainfall",
        unit="mm",
        description="Total seasonal rainfall accumulated over the cropping season.",
        hard_min=0.0,
        hard_max=6000.0,
        train_min=80.0,
        train_max=2395.0,
        train_median=810.0,
        step=25.0,
    ),
    "avg_temp_c": NumericFeatureSpec(
        name="avg_temp_c",
        label="Average Temperature",
        unit="°C",
        description="Mean seasonal air temperature in degrees Celsius.",
        hard_min=10.0,
        hard_max=45.0,
        train_min=25.3,
        train_max=31.4,
        train_median=28.1,
        step=0.1,
    ),
    "fertilizer_kg_per_ha": NumericFeatureSpec(
        name="fertilizer_kg_per_ha",
        label="Fertilizer Applied",
        unit="kg/ha",
        description="Total fertilizer applied per hectare (optional; blank uses training median 90.0 kg/ha).",
        hard_min=0.0,
        hard_max=1000.0,
        train_min=0.0,
        train_max=185.0,
        train_median=90.0,
        step=5.0,
        allow_missing=True,
    ),
    "soil_ph": NumericFeatureSpec(
        name="soil_ph",
        label="Soil pH",
        unit="pH",
        description="Soil acidity/alkalinity on the 0–14 scale (optional; blank uses training median 5.99).",
        hard_min=0.0,
        hard_max=14.0,
        train_min=4.50,
        train_max=7.80,
        train_median=5.99,
        step=0.1,
        allow_missing=True,
    ),
    "pest_damage_index": NumericFeatureSpec(
        name="pest_damage_index",
        label="Pest Damage Index",
        unit="0–1 scale",
        description="Observed seasonal pest damage index from 0.00 (none) to 1.00 (total loss).",
        hard_min=0.0,
        hard_max=1.0,
        train_min=0.00,
        train_max=0.77,
        train_median=0.22,
        step=0.02,
    ),
    "typhoons_in_season": NumericFeatureSpec(
        name="typhoons_in_season",
        label="Typhoons in Season",
        unit="count",
        description="Number of typhoons affecting the farm during the cropping season.",
        hard_min=0.0,
        hard_max=20.0,
        train_min=0.0,
        train_max=6.0,
        train_median=0.0,
        step=1.0,
        is_integer=True,
    ),
    "farmer_experience_yrs": NumericFeatureSpec(
        name="farmer_experience_yrs",
        label="Farmer Experience",
        unit="years",
        description="Years of rice farming experience.",
        hard_min=0.0,
        hard_max=80.0,
        train_min=1.0,
        train_max=44.0,
        train_median=22.0,
        step=1.0,
        is_integer=True,
    ),
    "mechanized": NumericFeatureSpec(
        name="mechanized",
        label="Mechanized Farming",
        unit="Yes/No",
        description="Whether mechanized farm equipment was used (1 = Yes, 0 = No).",
        hard_min=0.0,
        hard_max=1.0,
        train_min=0.0,
        train_max=1.0,
        train_median=0.0,
        step=1.0,
        is_integer=True,
    ),
}

FEATURE_LABELS: dict[str, str] = {
    "province": "Province",
    "season": "Season",
    "rice_variety": "Rice Variety",
    "irrigation": "Irrigation",
    **{k: v.label for k, v in NUMERIC_SPECS.items()},
}

FEATURE_UNITS: dict[str, str] = {
    "province": "",
    "season": "",
    "rice_variety": "",
    "irrigation": "",
    **{k: v.unit for k, v in NUMERIC_SPECS.items()},
}

# Season-conditional training bounds for helpful consistency warnings
SEASON_TRAINING_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "Dry": {"rainfall_mm": (80.0, 1107.0), "typhoons_in_season": (0.0, 2.0)},
    "Wet": {"rainfall_mm": (397.0, 2416.0), "typhoons_in_season": (0.0, 6.0)},
}

# Notebook 5-fold cross-validation comparison results (CS 105 notebook Cell 10)
CV_COMPARISON_RESULTS: list[dict[str, Any]] = [
    {
        "Model": "Gradient Boosting (Selected)",
        "CV RMSE (tons/ha)": 0.477,
        "Fold RMSE SD": 0.024,
        "Best Hyperparameters": "n_estimators=200, learning_rate=0.1, max_depth=2",
    },
    {
        "Model": "Random Forest",
        "CV RMSE (tons/ha)": 0.553,
        "Fold RMSE SD": 0.022,
        "Best Hyperparameters": "n_estimators=100, max_depth=14, min_samples_leaf=1",
    },
    {
        "Model": "Linear Regression",
        "CV RMSE (tons/ha)": 0.560,
        "Fold RMSE SD": 0.018,
        "Best Hyperparameters": "Default (OLS baseline)",
    },
]

# Predefined demo scenarios for quick exploration and live presentation
DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "Typical Farm (Training Reference)": {
        "description": "Median numeric inputs and most-frequent categories from the 1,600-farm training set.",
        "values": {
            "province": "Iloilo",
            "season": "Dry",
            "rice_variety": "Inbred",
            "irrigation": "Irrigated",
            "farm_area_ha": 1.35,
            "rainfall_mm": 810.0,
            "avg_temp_c": 28.1,
            "fertilizer_kg_per_ha": 90.0,
            "soil_ph": 5.99,
            "pest_damage_index": 0.22,
            "typhoons_in_season": 0,
            "farmer_experience_yrs": 22,
            "mechanized": 0,
        },
    },
    "High-Yield Irrigated Hybrid": {
        "description": "Mechanized irrigated Hybrid farm with optimal soil pH, low pest pressure, and zero typhoons.",
        "values": {
            "province": "Iloilo",
            "season": "Dry",
            "rice_variety": "Hybrid",
            "irrigation": "Irrigated",
            "farm_area_ha": 1.80,
            "rainfall_mm": 540.0,
            "avg_temp_c": 28.4,
            "fertilizer_kg_per_ha": 135.0,
            "soil_ph": 6.10,
            "pest_damage_index": 0.08,
            "typhoons_in_season": 0,
            "farmer_experience_yrs": 28,
            "mechanized": 1,
        },
    },
    "Typhoon-Impacted Rainfed Farm": {
        "description": "Wet-season rainfed Traditional variety experiencing 3 typhoons, acidic soil, and higher pest damage.",
        "values": {
            "province": "Antique",
            "season": "Wet",
            "rice_variety": "Traditional",
            "irrigation": "Rainfed",
            "farm_area_ha": 1.10,
            "rainfall_mm": 1750.0,
            "avg_temp_c": 27.3,
            "fertilizer_kg_per_ha": 55.0,
            "soil_ph": 5.10,
            "pest_damage_index": 0.48,
            "typhoons_in_season": 3,
            "farmer_experience_yrs": 14,
            "mechanized": 0,
        },
    },
    "Notebook Verified Case (Missing Soil pH)": {
        "description": "Exact first held-out test farm from the notebook (soil pH blank → median imputed; predicts 3.58 tons/ha).",
        "values": {
            "province": "Negros Occidental",
            "season": "Wet",
            "rice_variety": "Traditional",
            "irrigation": "Irrigated",
            "farm_area_ha": 3.93,
            "rainfall_mm": 1939.0,
            "avg_temp_c": 26.9,
            "fertilizer_kg_per_ha": 85.0,
            "soil_ph": None,
            "pest_damage_index": 0.10,
            "typhoons_in_season": 1,
            "farmer_experience_yrs": 4,
            "mechanized": 0,
        },
    },
    "Invalid Input Test (Demo Error Handling)": {
        "description": "Intentionally invalid values (negative rainfall, pH > 14, pest index > 1) to demonstrate graceful validation.",
        "values": {
            "province": "Capiz",
            "season": "Wet",
            "rice_variety": "Inbred",
            "irrigation": "Irrigated",
            "farm_area_ha": -1.5,
            "rainfall_mm": -200.0,
            "avg_temp_c": 28.0,
            "fertilizer_kg_per_ha": 90.0,
            "soil_ph": 16.5,
            "pest_damage_index": 1.45,
            "typhoons_in_season": -2,
            "farmer_experience_yrs": 15,
            "mechanized": 0,
        },
    },
}

DISCLAIMER_SHORT = (
    "**Educational Use Only (Synthetic Data):** This application uses a regression model trained on the "
    "instructor-provided `S2_rice_yield_western_visayas.csv` synthetic dataset for CS 105. "
    "Predictions are for classroom demonstration and scenario exploration only and must **not** be used "
    "for real-world farming, financial, or agricultural policy decisions."
)

DISCLAIMER_EXTENDED = (
    "All records in `S2_rice_yield_western_visayas.csv` are synthetic educational data created for CS 105. "
    "End-of-season variables such as total seasonal rainfall, observed pest damage index, and typhoon counts "
    "must be supplied as observed values or scenario assumptions. Held-out performance metrics reflect accuracy "
    "on synthetic records from the same data-generating process; deploying a yield model for real agricultural "
    "decisions would require representative, independent field data and multi-season validation across provinces."
)

# Color palette (aligned with notebook teal-green & terracotta)
COLOR_PRIMARY = "#1F6F5B"
COLOR_PRIMARY_LIGHT = "#DDF0EA"
COLOR_NEGATIVE = "#B8502A"
COLOR_NEGATIVE_LIGHT = "#FBEAE3"
COLOR_NEUTRAL = "#6B7C75"
COLOR_ACCENT = "#D98A1E"
