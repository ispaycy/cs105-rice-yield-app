"""Model loading, prediction, explanation, and held-out evaluation service."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    FEATURE_UNITS,
    ID_COLUMN,
    NUMERIC_FEATURES,
    NUMERIC_SPECS,
    TARGET_COLUMN,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_CANDIDATES = [
    PROJECT_ROOT / "Artifacts" / "rice_yield_pipeline.joblib",
    PROJECT_ROOT / "artifacts" / "rice_yield_pipeline.joblib",
]
DATASET_CANDIDATES = [
    PROJECT_ROOT / "S2_rice_yield_western_visayas.csv",
]


def resolve_model_path() -> Path:
    """Locate the saved joblib pipeline safely on both Windows and case-sensitive Linux."""
    for candidate in MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(p) for p in MODEL_CANDIDATES)
    raise FileNotFoundError(
        f"Saved model pipeline not found. Looked in: {searched}"
    )


def resolve_dataset_path() -> Path | None:
    """Locate the synthetic dataset CSV if present in the repository."""
    for candidate in DATASET_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def load_pipeline(model_path: Path | None = None) -> Pipeline:
    """Load the serialized scikit-learn pipeline from disk."""
    path = model_path or resolve_model_path()
    pipeline = joblib.load(path)
    if not hasattr(pipeline, "predict"):
        raise TypeError(f"Loaded artifact at {path} is not a valid scikit-learn estimator.")
    return pipeline


def extract_reference_profile(pipeline: Pipeline) -> dict[str, Any]:
    """Extract the exact training-set typical profile (medians & modes) from the pipeline."""
    preprocessing = pipeline.named_steps["preprocessing"]
    num_imputer = preprocessing.named_transformers_["numeric"].named_steps["imputer"]
    cat_imputer = preprocessing.named_transformers_["categorical"].named_steps["imputer"]

    profile: dict[str, Any] = {}
    for col, stat in zip(NUMERIC_FEATURES, num_imputer.statistics_):
        if col in {"typhoons_in_season", "farmer_experience_yrs", "mechanized"}:
            profile[col] = int(round(float(stat)))
        else:
            profile[col] = float(stat)
    for col, stat in zip(CATEGORICAL_FEATURES, cat_imputer.statistics_):
        profile[col] = str(stat)
    return profile


def format_feature_value(feature: str, value: Any, imputed_val: float | None = None) -> str:
    """Human-readable display of a feature value (including imputed values)."""
    if feature == "mechanized":
        try:
            return "Yes (1)" if int(round(float(value))) == 1 else "No (0)"
        except (TypeError, ValueError):
            return str(value)
    if feature in CATEGORICAL_FEATURES:
        return str(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        if imputed_val is not None:
            unit = FEATURE_UNITS[feature]
            return f"Blank → imputed {imputed_val:.2f} {unit}".strip()
        return "Blank (imputed)"
    spec = NUMERIC_SPECS[feature]
    if spec.is_integer:
        return f"{int(round(float(value)))} {spec.unit}".strip()
    if feature == "rainfall_mm":
        return f"{float(value):,.0f} {spec.unit}".strip()
    if feature == "fertilizer_kg_per_ha":
        return f"{float(value):.1f} {spec.unit}".strip()
    return f"{float(value):.2f} {spec.unit}".strip()


def predict_yield(pipeline: Pipeline, input_df: pd.DataFrame) -> np.ndarray:
    """Run prediction using the saved pipeline, enforcing exact feature column order."""
    ordered = input_df[ALL_FEATURES].copy()
    return np.asarray(pipeline.predict(ordered), dtype=float)


@dataclass
class ExplanationBundle:
    """Both exact additive contributions and notebook-style local sensitivities."""

    predicted_yield: float
    training_mean_baseline: float
    reference_profile_prediction: float
    additive_df: pd.DataFrame
    sensitivity_df: pd.DataFrame
    top_positive: list[dict[str, Any]]
    top_negative: list[dict[str, Any]]


def explain_prediction(
    pipeline: Pipeline,
    input_df: pd.DataFrame,
    reference_profile: dict[str, Any] | None = None,
) -> ExplanationBundle:
    """Compute exact additive tree-path contributions and notebook local sensitivities."""
    ordered = input_df[ALL_FEATURES].iloc[[0]].copy()
    pred_yield = float(pipeline.predict(ordered)[0])
    ref = reference_profile or extract_reference_profile(pipeline)
    ref_df = pd.DataFrame([ref], columns=ALL_FEATURES)
    ref_pred = float(pipeline.predict(ref_df)[0])

    # 1. Exact additive tree-path decomposition (Saabas) for GradientBoostingRegressor
    pre = pipeline.named_steps["preprocessing"]
    gbr = pipeline.named_steps["model"]
    transformed = pre.transform(ordered)
    out_names = pre.get_feature_names_out()

    baseline = float(gbr.init_.constant_[0, 0])
    lr = float(gbr.learning_rate)
    encoded_contribs = np.zeros(transformed.shape[1], dtype=float)

    for est in gbr.estimators_.ravel():
        tree = est.tree_
        node = 0
        while tree.children_left[node] != -1:
            feat_idx = int(tree.feature[node])
            thresh = float(tree.threshold[node])
            next_node = (
                int(tree.children_left[node])
                if transformed[0, feat_idx] <= thresh
                else int(tree.children_right[node])
            )
            encoded_contribs[feat_idx] += lr * (
                float(tree.value[next_node, 0, 0]) - float(tree.value[node, 0, 0])
            )
            node = next_node

    grouped_contribs: dict[str, float] = {feat: 0.0 for feat in ALL_FEATURES}
    for name, val in zip(out_names, encoded_contribs):
        if name.startswith("numeric__"):
            orig_feat = name[len("numeric__") :]
            grouped_contribs[orig_feat] += float(val)
        elif name.startswith("categorical__"):
            rest = name[len("categorical__") :]
            for cat in CATEGORICAL_FEATURES:
                if rest.startswith(cat + "_"):
                    grouped_contribs[cat] += float(val)
                    break

    raw_row = ordered.iloc[0].to_dict()
    additive_rows = []
    for feat in ALL_FEATURES:
        imputed_val = ref[feat] if feat in NUMERIC_FEATURES else None
        contrib = grouped_contribs[feat]
        additive_rows.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "input_display": format_feature_value(feat, raw_row[feat], imputed_val),
                "contribution": contrib,
                "abs_contribution": abs(contrib),
            }
        )
    additive_df = (
        pd.DataFrame(additive_rows)
        .sort_values("abs_contribution", ascending=False)
        .reset_index(drop=True)
    )

    # 2. Local sensitivity relative to typical farm profile (exact notebook Cell 15 method)
    ref_changes = pd.concat([ordered] * len(ALL_FEATURES), ignore_index=True)
    for row_idx, col in enumerate(ALL_FEATURES):
        ref_changes.loc[row_idx, col] = ref[col]
    counterfactual_preds = pipeline.predict(ref_changes)
    sensitivities = pred_yield - counterfactual_preds

    sens_rows = []
    for feat, sens in zip(ALL_FEATURES, sensitivities):
        imputed_val = ref[feat] if feat in NUMERIC_FEATURES else None
        sens_rows.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "input_display": format_feature_value(feat, raw_row[feat], imputed_val),
                "reference_display": format_feature_value(feat, ref[feat]),
                "sensitivity": float(sens),
                "abs_sensitivity": abs(float(sens)),
            }
        )
    sensitivity_df = (
        pd.DataFrame(sens_rows)
        .sort_values("abs_sensitivity", ascending=False)
        .reset_index(drop=True)
    )

    # Top upward and downward drivers from exact additive contributions
    top_pos = (
        additive_df[additive_df["contribution"] > 0.01]
        .sort_values("contribution", ascending=False)
        .head(3)
        .to_dict(orient="records")
    )
    top_neg = (
        additive_df[additive_df["contribution"] < -0.01]
        .sort_values("contribution", ascending=True)
        .head(3)
        .to_dict(orient="records")
    )

    return ExplanationBundle(
        predicted_yield=pred_yield,
        training_mean_baseline=baseline,
        reference_profile_prediction=ref_pred,
        additive_df=additive_df,
        sensitivity_df=sensitivity_df,
        top_positive=top_pos,
        top_negative=top_neg,
    )


def compute_what_if_curve(
    pipeline: Pipeline,
    input_df: pd.DataFrame,
    feature_name: str,
    num_points: int = 35,
) -> pd.DataFrame:
    """Compute partial prediction curve for one numeric feature holding others constant."""
    spec = NUMERIC_SPECS[feature_name]
    ordered = input_df[ALL_FEATURES].iloc[[0]].copy()
    if spec.is_integer:
        grid = np.arange(int(spec.train_min), int(spec.train_max) + 1, dtype=int)
    else:
        grid = np.linspace(spec.train_min, spec.train_max, num_points)
    sweep_df = pd.concat([ordered] * len(grid), ignore_index=True)
    sweep_df[feature_name] = grid
    preds = pipeline.predict(sweep_df)
    return pd.DataFrame({feature_name: grid, "predicted_yield": preds})


@dataclass
class EvaluationSummary:
    """Dataset statistics and held-out test results computed from the saved pipeline."""

    dataset_available: bool
    n_total: int
    n_train: int
    n_test: int
    n_duplicates: int
    missing_counts: dict[str, int]
    test_mae: float
    test_rmse: float
    test_r2: float
    mean_signed_error: float
    train_yield_values: np.ndarray
    train_yield_median: float
    train_yield_q25: float
    train_yield_q75: float
    test_results_df: pd.DataFrame
    season_metrics_df: pd.DataFrame
    province_metrics_df: pd.DataFrame
    permutation_importance_df: pd.DataFrame
    feature_schema_df: pd.DataFrame
    province_yield_df: pd.DataFrame


def compute_evaluation_summary(
    pipeline: Pipeline,
    csv_path: Path | None = None,
    seed: int = 42,
) -> EvaluationSummary:
    """Reproduce the notebook's 80/20 split and evaluate the saved pipeline on held-out data."""
    path = csv_path or resolve_dataset_path()
    if path is None or not path.is_file():
        # Graceful fallback if CSV is absent in a minimal deployment
        return EvaluationSummary(
            dataset_available=False,
            n_total=2000,
            n_train=1600,
            n_test=400,
            n_duplicates=0,
            missing_counts={"fertilizer_kg_per_ha": 60, "soil_ph": 60},
            test_mae=0.386,
            test_rmse=0.490,
            test_r2=0.789,
            mean_signed_error=-0.011,
            train_yield_values=np.array([3.75]),
            train_yield_median=3.75,
            train_yield_q25=3.01,
            train_yield_q75=4.42,
            test_results_df=pd.DataFrame(),
            season_metrics_df=pd.DataFrame(
                [
                    {"Season": "Dry", "Test Farms": 192, "MAE (tons/ha)": 0.379, "RMSE (tons/ha)": 0.483},
                    {"Season": "Wet", "Test Farms": 208, "MAE (tons/ha)": 0.392, "RMSE (tons/ha)": 0.496},
                ]
            ),
            province_metrics_df=pd.DataFrame(),
            permutation_importance_df=pd.DataFrame(),
            feature_schema_df=pd.DataFrame(),
            province_yield_df=pd.DataFrame(),
        )

    raw = pd.read_csv(path)
    n_duplicates = int(raw.duplicated().sum())
    missing_counts = {col: int(cnt) for col, cnt in raw.isna().sum().items() if cnt > 0}

    data = raw.drop_duplicates().dropna(subset=[TARGET_COLUMN]).copy()
    train, test = train_test_split(data, test_size=0.20, random_state=seed)

    x_test = test[ALL_FEATURES]
    y_test = test[TARGET_COLUMN].to_numpy(dtype=float)
    preds = np.asarray(pipeline.predict(x_test), dtype=float)
    residuals = y_test - preds

    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))
    mse_signed = float(np.mean(residuals))

    test_results_df = test[[ID_COLUMN, "province", "season", "rice_variety", "irrigation"]].copy()
    test_results_df["actual_yield"] = y_test
    test_results_df["predicted_yield"] = preds
    test_results_df["residual"] = residuals
    test_results_df["abs_error"] = np.abs(residuals)

    season_rows = []
    for season_name, grp in test_results_df.groupby("season"):
        season_rows.append(
            {
                "Season": season_name,
                "Test Farms": int(len(grp)),
                "MAE (tons/ha)": round(float(grp["abs_error"].mean()), 3),
                "RMSE (tons/ha)": round(float(np.sqrt(np.mean(grp["residual"] ** 2))), 3),
                "Mean Bias (tons/ha)": round(float(grp["residual"].mean()), 3),
            }
        )
    season_metrics_df = pd.DataFrame(season_rows)

    prov_rows = []
    for prov_name, grp in test_results_df.groupby("province"):
        prov_rows.append(
            {
                "Province": prov_name,
                "Test Farms": int(len(grp)),
                "MAE (tons/ha)": round(float(grp["abs_error"].mean()), 3),
                "RMSE (tons/ha)": round(float(np.sqrt(np.mean(grp["residual"] ** 2))), 3),
                "Mean Actual Yield": round(float(grp["actual_yield"].mean()), 2),
            }
        )
    province_metrics_df = pd.DataFrame(prov_rows).sort_values("MAE (tons/ha)").reset_index(drop=True)

    # Held-out permutation importance matching notebook Cell 13
    perm = permutation_importance(
        pipeline,
        x_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=seed,
    )
    perm_df = (
        pd.DataFrame(
            {
                "feature": ALL_FEATURES,
                "label": [FEATURE_LABELS[f] for f in ALL_FEATURES],
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Feature schema summary table for About page
    schema_rows = []
    for col in CATEGORICAL_FEATURES:
        mode_val = str(train[col].mode().iloc[0])
        categories = ", ".join(sorted(train[col].dropna().unique().tolist()))
        schema_rows.append(
            {
                "Feature": FEATURE_LABELS[col],
                "Column Name": col,
                "Type": "Categorical",
                "Training Range / Values": categories,
                "Typical (Mode / Median)": mode_val,
                "Missing (All 2,000)": int(raw[col].isna().sum()),
            }
        )
    for col in NUMERIC_FEATURES:
        spec = NUMERIC_SPECS[col]
        if col == "mechanized":
            range_str = "0 (No), 1 (Yes)"
            typical_str = f"0 (No) — {train[col].mean() * 100:.1f}% mechanized"
        elif spec.is_integer:
            range_str = f"{int(train[col].min())}–{int(train[col].max())} {spec.unit}"
            typical_str = f"{int(round(train[col].median()))} {spec.unit}"
        else:
            range_str = f"{train[col].min():.2f}–{train[col].max():.2f} {spec.unit}"
            typical_str = f"{train[col].median():.2f} {spec.unit}"
        schema_rows.append(
            {
                "Feature": spec.label,
                "Column Name": col,
                "Type": "Binary (0/1)" if col == "mechanized" else ("Integer" if spec.is_integer else "Continuous"),
                "Training Range / Values": range_str,
                "Typical (Mode / Median)": typical_str,
                "Missing (All 2,000)": int(raw[col].isna().sum()),
            }
        )
    feature_schema_df = pd.DataFrame(schema_rows)

    train_yields = train[TARGET_COLUMN].to_numpy(dtype=float)
    province_yield_df = train[["province", "season", TARGET_COLUMN]].copy()

    return EvaluationSummary(
        dataset_available=True,
        n_total=int(len(data)),
        n_train=int(len(train)),
        n_test=int(len(test)),
        n_duplicates=n_duplicates,
        missing_counts=missing_counts,
        test_mae=mae,
        test_rmse=rmse,
        test_r2=r2,
        mean_signed_error=mse_signed,
        train_yield_values=train_yields,
        train_yield_median=float(np.median(train_yields)),
        train_yield_q25=float(np.quantile(train_yields, 0.25)),
        train_yield_q75=float(np.quantile(train_yields, 0.75)),
        test_results_df=test_results_df,
        season_metrics_df=season_metrics_df,
        province_metrics_df=province_metrics_df,
        permutation_importance_df=perm_df,
        feature_schema_df=feature_schema_df,
        province_yield_df=province_yield_df,
    )
