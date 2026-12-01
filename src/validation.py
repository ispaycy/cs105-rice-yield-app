"""Input parsing and graceful validation for single-farm and batch predictions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ALL_FEATURES,
    ALLOWED_CATEGORIES,
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    NUMERIC_FEATURES,
    NUMERIC_SPECS,
    OPTIONAL_NUMERIC_FEATURES,
    SEASON_TRAINING_RANGES,
)


@dataclass
class ValidationResult:
    """Outcome of validating a single farm input record."""

    is_valid: bool
    cleaned_record: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    imputations: list[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert the validated record into a single-row DataFrame in pipeline column order."""
        if not self.is_valid:
            raise ValueError("Cannot create a prediction DataFrame from an invalid record.")
        return pd.DataFrame([self.cleaned_record], columns=ALL_FEATURES)


@dataclass
class BatchValidationResult:
    """Outcome of validating an uploaded CSV DataFrame."""

    structural_errors: list[str] = field(default_factory=list)
    valid_df: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=ALL_FEATURES))
    valid_row_indices: list[int] = field(default_factory=list)
    invalid_rows: list[dict[str, Any]] = field(default_factory=list)
    row_warnings: list[dict[str, Any]] = field(default_factory=list)
    imputation_count: int = 0


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _parse_mechanized(value: Any) -> tuple[int | None, str | None]:
    """Parse mechanized indicator from bool, int, float, or Yes/No string."""
    if _is_missing(value):
        return None, "Mechanized Farming is required (choose Yes/1 or No/0)."
    if isinstance(value, bool):
        return int(value), None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "yes", "true", "y"}:
            return 1, None
        if normalized in {"0", "no", "false", "n"}:
            return 0, None
        return None, f"Mechanized Farming received '{value}'; expected Yes/No or 1/0."
    try:
        numeric_val = float(value)
    except (TypeError, ValueError):
        return None, f"Mechanized Farming received '{value}'; expected Yes/No or 1/0."
    if not math.isfinite(numeric_val) or numeric_val not in (0.0, 1.0):
        return None, f"Mechanized Farming must be 0 (No) or 1 (Yes); received {value}."
    return int(numeric_val), None


def _parse_category(col: str, value: Any) -> tuple[str | None, str | None]:
    label = FEATURE_LABELS[col]
    allowed = ALLOWED_CATEGORIES[col]
    if _is_missing(value):
        return None, f"{label} is required. Allowed values: {', '.join(allowed)}."
    text = str(value).strip()
    if text in allowed:
        return text, None
    lower_map = {item.lower(): item for item in allowed}
    if text.lower() in lower_map:
        return lower_map[text.lower()], None
    return (
        None,
        f"{label} '{text}' is not recognized. Allowed values: {', '.join(allowed)}.",
    )


def _parse_numeric(col: str, value: Any) -> tuple[float | int | None, str | None, str | None]:
    """Return (parsed_value, error_message, imputation_notice)."""
    spec = NUMERIC_SPECS[col]
    if col == "mechanized":
        parsed_mech, err = _parse_mechanized(value)
        return parsed_mech, err, None

    if _is_missing(value):
        if spec.allow_missing:
            notice = (
                f"{spec.label} was left blank; the saved pipeline will impute the "
                f"training median ({spec.train_median:.2f} {spec.unit})."
            )
            return np.nan, None, notice
        return None, f"{spec.label} is required and cannot be blank.", None

    if isinstance(value, bool):
        return None, f"{spec.label} must be a numeric value, not a boolean.", None

    try:
        num = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None, f"{spec.label} must be a valid number (received '{value}').", None

    if not math.isfinite(num):
        return None, f"{spec.label} must be a finite number.", None

    if spec.is_integer:
        if not float(num).is_integer():
            return (
                None,
                f"{spec.label} must be a whole number (received {value}).",
                None,
            )
        num_val: float | int = int(round(num))
    else:
        num_val = float(num)

    # Hard physical / domain range checks
    if spec.strict_gt_min and num_val <= spec.hard_min:
        return (
            None,
            f"{spec.label} must be greater than {spec.hard_min:g} {spec.unit} (received {num_val:g}).",
            None,
        )
    if not spec.strict_gt_min and num_val < spec.hard_min:
        return (
            None,
            f"{spec.label} cannot be less than {spec.hard_min:g} {spec.unit} (received {num_val:g}).",
            None,
        )
    if num_val > spec.hard_max:
        return (
            None,
            f"{spec.label} cannot exceed {spec.hard_max:g} {spec.unit} (received {num_val:g}).",
            None,
        )

    return num_val, None, None


def validate_farm_input(raw_input: dict[str, Any]) -> ValidationResult:
    """Validate and normalize a single farm's 13 input predictors.

    Hard errors block prediction cleanly with actionable messages.
    Soft warnings flag extrapolation beyond the synthetic training distribution
    or unusual season/weather combinations while still permitting prediction.
    """
    errors: list[str] = []
    warnings: list[str] = []
    imputations: list[str] = []
    cleaned: dict[str, Any] = {}

    if not isinstance(raw_input, dict):
        return ValidationResult(
            is_valid=False,
            errors=["Input payload must be a dictionary of farm features."],
        )

    # Validate categorical features
    for col in CATEGORICAL_FEATURES:
        parsed_cat, err = _parse_category(col, raw_input.get(col))
        if err:
            errors.append(err)
        else:
            cleaned[col] = parsed_cat

    # Validate numeric features
    for col in NUMERIC_FEATURES:
        parsed_num, err, imp_notice = _parse_numeric(col, raw_input.get(col))
        if err:
            errors.append(err)
        else:
            cleaned[col] = parsed_num
            if imp_notice:
                imputations.append(imp_notice)

    if errors:
        return ValidationResult(
            is_valid=False,
            cleaned_record={},
            errors=errors,
            warnings=warnings,
            imputations=imputations,
        )

    # Soft warnings: check training range extrapolation
    for col in NUMERIC_FEATURES:
        if col == "mechanized":
            continue
        val = cleaned[col]
        if _is_missing(val):
            continue
        spec = NUMERIC_SPECS[col]
        if val < spec.train_min or val > spec.train_max:
            warnings.append(
                f"{spec.label} ({val:g} {spec.unit}) is outside the observed synthetic "
                f"training range ({spec.train_min:g}–{spec.train_max:g} {spec.unit}). "
                f"Tree-based models flatten outside training bounds, so treat this as an extrapolation."
            )

    # Soft warnings: season-conditional weather consistency
    season = cleaned["season"]
    season_ranges = SEASON_TRAINING_RANGES.get(season, {})
    rain = cleaned["rainfall_mm"]
    rain_lo, rain_hi = season_ranges.get("rainfall_mm", (80.0, 2416.0))
    if rain < rain_lo or rain > rain_hi:
        warnings.append(
            f"Seasonal rainfall of {rain:g} mm is unusual for the {season} season "
            f"(training {season} range: {rain_lo:g}–{rain_hi:g} mm)."
        )

    typhoons = cleaned["typhoons_in_season"]
    typ_lo, typ_hi = season_ranges.get("typhoons_in_season", (0.0, 6.0))
    if typhoons > typ_hi:
        warnings.append(
            f"{int(typhoons)} typhoons during the {season} season exceeds the "
            f"training {season} maximum ({int(typ_hi)})."
        )

    return ValidationResult(
        is_valid=True,
        cleaned_record=cleaned,
        errors=[],
        warnings=warnings,
        imputations=imputations,
    )


def validate_batch_dataframe(df: pd.DataFrame) -> BatchValidationResult:
    """Validate an uploaded CSV DataFrame row-by-row without crashing on malformed entries."""
    result = BatchValidationResult()

    if df is None or df.empty:
        result.structural_errors.append("The uploaded CSV file contains no data rows.")
        return result

    # Normalize column names by stripping leading/trailing whitespace
    normalized_df = df.copy()
    normalized_df.columns = [str(c).strip() for c in normalized_df.columns]

    required_cols = [c for c in ALL_FEATURES if c not in OPTIONAL_NUMERIC_FEATURES]
    missing_required = [c for c in required_cols if c not in normalized_df.columns]
    if missing_required:
        result.structural_errors.append(
            f"Missing required column(s): {', '.join(missing_required)}."
        )
        return result

    # Add optional numeric columns as NaN if omitted from the CSV
    for opt_col in OPTIONAL_NUMERIC_FEATURES:
        if opt_col not in normalized_df.columns:
            normalized_df[opt_col] = np.nan

    valid_records: list[dict[str, Any]] = []
    for idx, row in normalized_df.iterrows():
        raw_dict = {col: row[col] for col in ALL_FEATURES}
        row_val = validate_farm_input(raw_dict)
        row_number = int(idx) + 1  # 1-based data row index
        if row_val.is_valid:
            valid_records.append(row_val.cleaned_record)
            result.valid_row_indices.append(int(idx))
            if row_val.imputations:
                result.imputation_count += len(row_val.imputations)
            if row_val.warnings:
                result.row_warnings.append(
                    {"Row": row_number, "Warnings": " | ".join(row_val.warnings)}
                )
        else:
            result.invalid_rows.append(
                {"Row": row_number, "Errors": " | ".join(row_val.errors)}
            )

    if valid_records:
        result.valid_df = pd.DataFrame(valid_records, columns=ALL_FEATURES)
    else:
        result.valid_df = pd.DataFrame(columns=ALL_FEATURES)

    return result
