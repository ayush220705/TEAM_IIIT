# SOLARLENS — Rooftop Solar Generation Forecasting & OERC Financial Engine

**Team:** TEAM_IIIT (IIIT Bhubaneswar)  
**Problem Track:** Statement 5 — Rooftop Solar Generation Forecasting & Adoption Acceleration

---

## Overview

**SOLARLENS** combines a physics-informed net-metering machine learning pipeline with an interactive consumer and utility decision platform:

1. **Physics-Guided Net-Metering Forecaster (`upgrade_wape.py`, `physics_and_ml.py`, `train_flexible.py`):**
   - Decomposes monthly rooftop solar generation using bidirectional smart-meter conservation (`Total Solar Generation = Grid Export + Behind-the-Meter Self-Consumption`).
   - Uses a two-stage hurdle ensemble (`HistGradientBoostingClassifier` for inverter activity + an L1 ensemble of `HistGradientBoostingRegressor` and `ExtraTreesRegressor` for self-consumption) validated via **5-Fold Consumer-Grouped Cross-Validation (`GroupKFold` on `cons_code`)** across 10,108 labeled utility billing records, achieving **0.1385 Out-of-Fold WAPE (9.25 kWh MAE)** against a duplicate-key baseline floor of ~0.07.

2. **Interactive Decision & 3D Rooftop Platform (`app.py`, `tariff_and_finance.py`):**
   - **3D Rooftop Layout & Capacity Visualizer:** Interactive rooftop area and 540 Wp panel layout preview.
   - **OERC FY 2026–27 Tariff & Net-Metering Financial Stress-Test Engine:** Models monthly bill offsets, net export credits, PM-Surya Ghar subsidies, and 25-year payback/IRR under Odisha Electricity Regulatory Commission tariff slabs.
   - **Engineer & Judge Mode:** Live model training, validation diagnostics, and Stage 2 prediction CSV export.

---

## Repository Structure

* `app.py` — Main Streamlit web application (Consumer + Engineer/Judge modes)
* `upgrade_wape.py` — 5-fold `GroupKFold` net-metering ensemble & submission generator
* `train_flexible.py` — Local training and split-validation helper
* `physics_and_ml.py` — Clear-sky physics baseline & quantile GBDT forecaster
* `tariff_and_finance.py` — OERC FY 2026–27 domestic tariff & 25-year ROI engine
* `run_official_data.py` — CLI training & submission audit utility
* `requirements.txt` — Python dependencies

---

## Quickstart

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
