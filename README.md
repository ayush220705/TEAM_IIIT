# SOLARLENS — Rooftop Solar Generation Forecasting & OERC Financial Engine

**Team:** TEAM_IIIT (IIIT Bhubaneswar)
**Problem Track:** Statement 5 — Rooftop Solar Generation Forecasting & Adoption Acceleration

## Overview

**SOLARLENS** combines a physics-informed net-metering machine learning pipeline with an interactive consumer and utility decision platform:

1. **Physics-Guided Net-Metering Forecaster (, ):**
   - Decomposes monthly rooftop solar generation into Grid Export + Behind-the-Meter Self-Consumption.
   - Uses a two-stage hurdle ensemble ( + L1  and ) validated via **5-Fold Consumer-Grouped Cross-Validation ()** across 10,108 utility billing records, achieving **0.1385 Out-of-Fold WAPE (9.25 kWh MAE)** against a duplicate-key baseline floor of ~0.07.

2. **Interactive Decision & 3D Rooftop Platform (, ):**
   - **3D Rooftop Layout & Capacity Visualizer**
   - **OERC FY 2026-27 Tariff & Net-Metering Financial Stress-Test Engine**
   - **Engineer & Judge Mode** for live validation and Stage 2 prediction CSV export.

## Quickstart


