# Demo Setup & Live Presentation Walkthrough

This guide prepares a smooth **3–5 minute live demonstration** of the Western Visayas Rice Yield Predictor for CS 105, covering every Member 3 requirement (saved pipeline inference, validated form, yield output in tons/ha, prediction explanation, graceful invalid-input handling, About the Model page, and synthetic-data disclaimer).

---

## 1. Pre-Demo Checklist (5 Minutes Before Presenting)

1. **Primary URL (Deployed App):** Open [https://cs105-rice-yield-app.streamlit.app/](https://cs105-rice-yield-app.streamlit.app/) in a browser tab so the app is already awake (Streamlit Cloud apps can sleep after inactivity).
2. **Local Backup (Offline Safety Net):** Start a local instance just in case classroom Wi-Fi drops:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   streamlit run app.py
   ```
3. **Optional Batch CSV Demo Files:** Either click **Download Mixed Valid + Invalid Test CSV** live inside the **Batch CSV Prediction** tab, or download it beforehand so it is ready to drag-and-drop.

---

## 2. Step-by-Step Live Walkthrough (~4 Minutes)

### Step 1 — Disclaimer & Baseline Prediction (~30 sec)
- Open the **Yield Predictor** page.
- Point out the amber **Educational Use Only (Synthetic Data)** banner at the top and sidebar summary (`Gradient Boosting`, held-out MAE `0.386 tons/ha`, RMSE `0.490`, R² `0.789`).
- Note that the app opens with the **Typical Farm (Training Reference)** profile loaded (Iloilo, Dry, Inbred, Irrigated, median numeric inputs), predicting **`4.39 tons/ha`**.

### Step 2 — High-Yield Scenario & Prediction Explanation (~60 sec)
- In **Quick Demo Scenarios**, choose **High-Yield Irrigated Hybrid** and click **Load Scenario**.
- Highlight the predicted yield in **tons per hectare** (hero card), total harvest (`tons`), training-set percentile rank, and vertical marker on the **Predicted Yield vs. Training Distribution** histogram.
- Scroll to **Which Inputs Contributed to This Prediction?**:
  - Point to the **Top Positive Contributors** card (Hybrid variety, Irrigated water source, low pest damage, mechanization, optimal soil pH).
  - Show the **Additive Feature Contributions** diverging bar chart (`Training Mean 3.704 + Sum of Contributions = Exact Predicted Yield`).
  - Switch briefly to **Typical-Farm Local Sensitivity (Notebook Method)** to show exact alignment with `Western_Visayas_Rice_Yield.ipynb` Cell 15.
  - Open **Interactive What-If Sensitivity Explorer** and select **Typhoons in Season** or **Soil pH** to show the live model response curve.

### Step 3 — Missing Optional Input & Notebook Parity Check (~45 sec)
- Choose **Notebook Verified Case (Missing Soil pH)** and click **Load Scenario**.
- Highlight two points:
  1. **Soil pH** is intentionally blank — the app shows the blue **Automatic Median Imputation Applied** notice (`5.99 pH`) from the saved pipeline's `SimpleImputer`.
  2. The predicted yield is **`3.58 tons/ha`**, and under **Typical-Farm Local Sensitivity**, the top three drivers (`Rice Variety: -0.633`, `Typhoons: -0.269`, `Pest Damage: +0.205`) match the modeling notebook verbatim.

### Step 4 — Graceful Invalid-Input Handling (~60 sec)
Demonstrate three distinct layers of input protection without any Python traceback or crash:
1. **Hard validation errors (Single-Farm Form):**
   - Select **Invalid Input Test (Demo Error Handling)** and click **Load Scenario**.
   - Show the clear red validation error list catching negative Farm Area (`-1.5 ha`), negative Rainfall (`-200 mm`), impossible Soil pH (`16.5`), Pest Damage Index above `1.0` (`1.45`), and negative Typhoons (`-2`). Prediction is cleanly blocked with actionable guidance.
2. **Soft extrapolation warning:**
   - Click **Reset**, change **Farm Area (ha)** to `15.0` (physically possible, but above the synthetic training max of `9.98 ha`), and click **Predict Rice Yield**.
   - Show the yellow **Extrapolation / Scenario Notice** warning while still returning a valid prediction.
3. **Malformed / Mixed Batch CSV handling (optional if time permits):**
   - Switch to the **Batch CSV Prediction** tab, download **Mixed Valid + Invalid Test CSV**, and upload it.
   - Show how the 4 valid rows get predicted and exported cleanly while the 2 invalid rows (unknown province `"Cebu"`, non-numeric `"not_a_number"`, non-integer `1.5` typhoons, and negative values) are cleanly isolated in an error table with row numbers and reasons.

### Step 5 — About the Model Page (~45 sec)
- Click **About the Model** in the left navigation sidebar.
- Briefly walk through:
  1. **Dataset Source:** `S2_rice_yield_western_visayas.csv` (2,000 synthetic Western Visayas farms, 80/20 split, 13 predictors, `farm_id` excluded).
  2. **Model Selection:** 5-fold CV comparison chart showing Gradient Boosting (`0.477`) beating Random Forest (`0.553`) and Linear Regression (`0.560`).
  3. **Held-Out Test Results (`n = 400`):** MAE `0.386 tons/ha`, RMSE `0.490 tons/ha`, R² `0.789`, Actual vs. Predicted scatter plot, residual histogram, and error breakdown by Season and Province.
  4. **Global Permutation Importance:** Top drivers (`Irrigation`, `Rice Variety`, `Typhoons in Season`) + non-causal disclaimer.
  5. **Responsible-Use Disclaimer:** Reiterate why synthetic educational models cannot be used directly for real farm advisory decisions.

---

## 3. Quick Q&A Talking Points

- **Why is `scikit-learn==1.8.0` pinned in `requirements.txt`?**
  - The saved pipeline (`rice_yield_pipeline.joblib`) was exported with scikit-learn 1.8.0 and NumPy 2.x. Loading pickled tree/loss structures across different minor versions (e.g., 1.9.x) raises `InconsistentVersionWarning` or `ModuleNotFoundError: No module named '_loss'`. Pinning `scikit-learn==1.8.0` guarantees deterministic, warning-free inference locally and on Streamlit Community Cloud.
- **How are feature contributions computed without external heavy libraries like SHAP?**
  - The app inspects the saved `GradientBoostingRegressor` trees directly via exact tree-path decomposition (Saabas method), summing node-value changes along each tree's decision path and aggregating one-hot categories back to the 13 raw inputs so `baseline + sum(contributions)` equals the exact predicted yield. It also provides the notebook's exact one-at-a-time local sensitivity comparison.
- **Are these feature contributions causal?**
  - No — both global permutation importance and local feature contributions describe how the fitted model reacts to synthetic training patterns where predictors can be correlated.
