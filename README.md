# Western Visayas Rice Yield Predictor (CS 105)

An interactive Streamlit web application that loads the saved scikit-learn regression pipeline (`Artifacts/rice_yield_pipeline.joblib`) to estimate seasonal rice yield in **tons per hectare**, explain which inputs contributed to each prediction, validate single-farm and batch CSV inputs gracefully, and document the synthetic dataset and held-out test performance.

> **Educational-Use Disclaimer (Synthetic Data):** This application uses a machine learning model trained on the instructor-provided `S2_rice_yield_western_visayas.csv` synthetic dataset for CS 105. Predictions and explanations are strictly for classroom demonstration and scenario exploration and must **not** be used for real-world farming, financial, or agricultural policy decisions.

**Public App Link:** [https://cs105-rice-yield-app.streamlit.app/](https://cs105-rice-yield-app.streamlit.app/)

---

## Features

- **Validated Single-Farm Input Form (`Yield Predictor` page):**
  - Collects all 13 predictors expected by the saved pipeline (`province`, `season`, `rice_variety`, `irrigation`, `farm_area_ha`, `rainfall_mm`, `avg_temp_c`, `fertilizer_kg_per_ha`, `soil_ph`, `pest_damage_index`, `typhoons_in_season`, `farmer_experience_yrs`, `mechanized`).
  - Supports leaving optional inputs (`fertilizer_kg_per_ha`, `soil_ph`) blank so the saved pipeline's training-median `SimpleImputer` applies automatically.
  - Enforces hard physical/domain validation (rejecting negative area/rainfall/typhoons, blank required fields, pH outside `0–14`, pest index outside `0–1`, non-integer counts, or unknown categories) with clear, actionable error messages and zero crashes.
  - Displays soft extrapolation warnings whenever valid numeric inputs fall outside the synthetic training range or typical seasonal bounds.
- **Predicted Yield in Tons per Hectare:**
  - Prominent yield readout (`tons/ha`) alongside estimated total harvest (`tons`), training-set percentile rank, comparison against the typical farm baseline, and an interactive yield distribution chart.
- **Prediction Explanations:**
  - **Exact Additive Feature Contributions:** Tree-path decomposition of the saved `GradientBoostingRegressor` starting from the exact training mean (`3.704 tons/ha`) so `mean + sum(contributions) = predicted yield`, paired with top positive/negative driver cards.
  - **Typical-Farm Local Sensitivity (Notebook Method):** Exact one-at-a-time counterfactual sensitivity relative to the typical training farm profile (matches Cell 15 of `Western_Visayas_Rice_Yield.ipynb`).
  - **Interactive What-If Sensitivity Explorer:** Sweep any numeric predictor across its training range while holding other inputs fixed.
- **Batch CSV Prediction & Error Handling:**
  - Download sample valid or mixed valid/invalid CSV templates, upload custom CSVs, report malformed files or row-level errors cleanly, and download predictions.
- **About the Model Page:**
  - Dataset source (`S2_rice_yield_western_visayas.csv`), feature schema, preprocessing pipeline, 5-fold cross-validation model comparison, live held-out test metrics (`MAE`, `RMSE`, `R²`, mean signed error), actual vs. predicted plot, residual distribution, seasonal/provincial error breakdown, held-out permutation importance, and responsible-use limitations.

---

## Model & Held-Out Evaluation Summary

| Metric / Property | Value |
| --- | --- |
| Saved Pipeline Artifact | `Artifacts/rice_yield_pipeline.joblib` |
| Selected Model | `GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=2, random_state=42)` |
| Dataset Split | 2,000 synthetic farms (1,600 train / 400 held-out test, `random_state=42`) |
| 5-Fold CV RMSE | **0.477 tons/ha** (SD `0.024`) vs. Random Forest `0.553` and Linear Regression `0.560` |
| Held-Out Test MAE | **0.386 tons/ha** (Dry: `0.379`, Wet: `0.392`) |
| Held-Out Test RMSE | **0.490 tons/ha** |
| Held-Out Test R² | **0.789** |
| Top Global Predictors (Permutation Importance) | `irrigation`, `rice_variety`, `typhoons_in_season`, `soil_ph`, `pest_damage_index` |

---

## Repository Structure

```text
CS_105/
├── app.py                              # Main Streamlit multi-page entry point
├── views/
│   ├── predictor.py                    # Yield Predictor & Batch CSV Prediction page
│   └── about_model.py                  # About the Model & Held-Out Evaluation page
├── src/
│   ├── config.py                       # Feature schema, validation bounds, demo presets, constants
│   ├── validation.py                   # Single-record and batch CSV validation engine
│   ├── model_service.py                # Pipeline loading, prediction, explanations, evaluation metrics
│   ├── charts.py                       # Interactive Plotly visualizers
│   └── ui_helpers.py                   # Shared Streamlit caching, CSS styling, disclaimer banner
├── tests/
│   └── test_app_logic.py               # Automated pytest suite (model parity, validation, explanations)
├── .streamlit/
│   └── config.toml                     # App visual theme & Streamlit settings
├── Artifacts/
│   └── rice_yield_pipeline.joblib      # Serialized scikit-learn 1.8.0 pipeline
├── S2_rice_yield_western_visayas.csv   # Instructor-provided CS 105 synthetic dataset
├── Western_Visayas_Rice_Yield.ipynb    # Modeling & evaluation notebook
├── requirements.txt                    # Deployment dependencies (pinned scikit-learn==1.8.0)
├── DEMO_SETUP.md                       # Live presentation walkthrough & invalid-input test cases
└── README.md                           # Project documentation & deployment guide
```

---

## Local Setup & Running the App

> **Important version note:** The saved pipeline (`Artifacts/rice_yield_pipeline.joblib`) was serialized with **`scikit-learn==1.8.0`** and **NumPy 2.x**. Always use a virtual environment with `requirements.txt` so the pipeline loads without version mismatch errors.

### Windows (PowerShell)

```powershell
# 1. Create and activate a virtual environment (Python 3.11–3.14 supported)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Running Automated Tests

Install `pytest` (if not already installed) and run the test suite from the project root:

```bash
pip install pytest
pytest -v
```

The test suite verifies:
- Zero-warning loading of `Artifacts/rice_yield_pipeline.joblib`
- Exact prediction parity with `Western_Visayas_Rice_Yield.ipynb` (`3.58 tons/ha` on `x_test[0]`, held-out MAE `0.386`, RMSE `0.490`, R² `0.789`)
- Exact additivity of tree-path feature contributions (`training_mean + sum(contributions) == predicted_yield`)
- Exact parity of notebook local sensitivities (`rice_variety: -0.633`, `typhoons_in_season: -0.269`, `pest_damage_index: +0.205`)
- Graceful handling of invalid single inputs, blank required fields, optional median-imputed inputs, extrapolation warnings, and malformed/mixed batch CSVs

---

## Deploying to Streamlit Community Cloud (Public App Link)

1. **Push this project to a public GitHub repository:**
   ```bash
   git init
   git add .
   git commit -m "Build Western Visayas Rice Yield Streamlit web app"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
   Verify that `Artifacts/rice_yield_pipeline.joblib`, `S2_rice_yield_western_visayas.csv`, `app.py`, `requirements.txt`, `src/`, `views/`, and `.streamlit/config.toml` are committed (and `.venv/` is ignored via `.gitignore`).
2. Go to **[share.streamlit.io](https://share.streamlit.io/)** and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub** and fill in:
   - **Repository:** `<your-username>/<your-repo>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings** and choose **Python 3.12** or **Python 3.13** (both have prebuilt Linux wheels for `scikit-learn==1.8.0`).
5. Click **Deploy!** Wait 1–2 minutes for dependencies to install and verify both pages load cleanly at [https://cs105-rice-yield-app.streamlit.app/](https://cs105-rice-yield-app.streamlit.app/).

---

## Group Member Contributions

| Group Member | Contribution | Primary Deliverables / Artifacts | Share (%) |
| --- | --- | --- | --- |
| Bobby Jr Balicbalic | Data exploration and preparation and proposal preparation | `S2_rice_yield_western_visayas.csv` EDA, preprocessing design, project proposal (`Western_Visayas_Rice_Yield.ipynb`) | 16.6% |
| Myke Danielle Mecha | Data exploration and preparation | Exploratory data analysis, missing-value & outlier inspection, feature preparation (`Western_Visayas_Rice_Yield.ipynb`) | 17% |
| Daniel Catedrilla | Model training and evaluation | Cross-validation comparison, hyperparameter tuning, held-out evaluation (`Western_Visayas_Rice_Yield.ipynb`, `Artifacts/rice_yield_pipeline.joblib`) | 16.6% |
| Julian Miguel Verbal | Model training and evaluation | Model evaluation metrics, permutation importance, pipeline serialization & verification (`Western_Visayas_Rice_Yield.ipynb`, `Artifacts/rice_yield_pipeline.joblib`) | 16.6% |
| Jerian Josh C. Palencia | Web App and Deployment | Streamlit multi-page web app, input validation, prediction explanations, documentation & demo setup (`app.py`, `views/`, `src/`, `DEMO_SETUP.md`) | 16.6% |
| Nathaniel S. Licera | Web App and Deployment | Streamlit multi-page web app, pipeline integration, automated tests, deployment & repository hosting (`app.py`, `src/`, `tests/`, `requirements.txt`, Streamlit Cloud) | 16.6% |

---

## Demo Setup

See [DEMO_SETUP.md](DEMO_SETUP.md) for the complete live presentation script, built-in preset scenarios, invalid-input demonstration cases, and Q&A talking points.
