# SOLARLENS — Rooftop Solar Forecasting & Consumer Calculator

**Team:** POWER TRIAD (`TEAM_IIIT_S5`)  
**Problem Statement:** Statement 5 — Rooftop Solar Generation Forecasting (Odisha)

SOLARLENS combines a net-metering machine learning engine (reconstructing hidden behind-the-meter self-consumption from utility billing data) with a homeowner-friendly Streamlit calculator calibrated to OERC FY 2026–27 domestic tariffs and PM-Surya Ghar subsidies.

---

## Application Overview (`app.py`)

The Streamlit dashboard is split into two tabs:

1. **🏠 Homeowner Calculator (3D Rooftop & ROI)**
   * Interactive 3D house model with tilted 540 Wp panels and shade-free zone sizing.
   * 3-way sizing cap across usable roof area, household electricity bills, and DISCOM sanctioned load.
   * P10–P50–P90 monthly solar yield estimates (NASA POWER climatology), OERC FY 2026–27 bill savings, PM-Surya Ghar subsidy, and a 5-scenario 25-year financial stress test.
2. **📊 Utility / ML View (Net-Metering Breakdown)**
   * Flexible `.parquet` / `.csv` file uploader (with manual input fallback when no file is uploaded) to inspect individual billing records by row number.
   * Interactive **Sankey energy-flow diagram** (`Rooftop Solar → Home Self-Consumption & Grid Export`, `Utility Grid → Home Import`).
   * Clear **2D stacked bar chart** comparing **ML Predicted Solar** (`Grid Export + Self-Consumption`) against **Actual Metered Solar** (when ground truth is present in the uploaded file).

---

## Core ML Engine

* **Model:** `UpgradedNetMeteringForecaster` (`upgrade_wape.py`)
* **Validation Performance:** `0.1385` WAPE / `9.25 kWh` MAE (5-fold `GroupKFold`)
* **Key Insight:** Standard net meters only record `tot_exp_units_kwh` (grid export) and miss daytime self-consumption. The model reconstructs behind-the-meter self-consumption so that:
  $$\text{Total Solar Generation} = \text{Grid Export} + \text{Estimated Self-Consumption}$$

---

## Run Locally

```bash
pip install streamlit pandas numpy plotly joblib pyarrow lightgbm xgboost
streamlit run app.py
