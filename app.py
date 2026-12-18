import math
import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from upgrade_wape import UpgradedNetMeteringForecaster
from physics_and_ml import (
    ODISHA_CITIES,
    fetch_nasa_monthly_psh,
    predict_monthly_quantiles,
)
from tariff_and_finance import (
    rupees_to_kwh,
    simulate_annual_bill_savings,
    run_25_year_cashflow,
)
from train_flexible import (
    read_any_table,
    train_and_evaluate,
    generate_s5_submission,
)

st.set_page_config(page_title="Honest Rooftop Solar Calculator — Odisha", layout="wide")

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASONAL_WEIGHTS = np.array([0.72, 0.70, 0.85, 1.05, 1.18, 1.12, 0.98, 0.95, 0.90, 0.84, 0.74, 0.72])


def build_3d_house_solar_figure(
    roof_length_ft: float,
    roof_breadth_ft: float,
    clear_pct: float,
    selected_kwp: float,
) -> go.Figure:
    """Builds a grounded 3D house model with fixed upright turntable rotation and tilted solar panels."""
    house_l = round(max(10.0, float(roof_length_ft)), 1)
    house_w = round(max(10.0, float(roof_breadth_ft)), 1)
    roof_sqft = house_l * house_w
    house_h = 11.0
    parapet_h = 1.8

    fig = go.Figure()

    # Fixed Ground Yard Base Plane
    pad = 6.0
    fig.add_trace(go.Mesh3d(
        x=[-pad, house_l + pad, house_l + pad, -pad],
        y=[-pad, -pad, house_w + pad, house_w + pad],
        z=[0.0, 0.0, 0.0, 0.0],
        i=[0, 0], j=[1, 2], k=[2, 3],
        color="#cbd5e1",
        opacity=0.65,
        name="Ground Base",
        hoverinfo="skip",
    ))

    # Main RCC House Walls
    vx = [0, house_l, house_l, 0, 0, house_l, house_l, 0]
    vy = [0, 0, house_w, house_w, 0, 0, house_w, house_w]
    vz = [0, 0, 0, 0, house_h, house_h, house_h, house_h]
    i_idx = [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2]
    j_idx = [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3]
    k_idx = [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6]

    fig.add_trace(go.Mesh3d(
        x=vx, y=vy, z=vz,
        i=i_idx, j=j_idx, k=k_idx,
        color="#e2e8f0",
        opacity=0.96,
        flatshading=True,
        name="RCC House Structure",
        hoverinfo="skip",
    ))

    edges = [
        ([0, house_l, house_l, 0, 0], [0, 0, house_w, house_w, 0], [0, 0, 0, 0, 0]),
        ([0, house_l, house_l, 0, 0], [0, 0, house_w, house_w, 0], [house_h] * 5),
        ([0, house_l, house_l, 0, 0], [0, 0, house_w, house_w, 0], [house_h + parapet_h] * 5),
    ]
    for ex, ey, ez in edges:
        fig.add_trace(go.Scatter3d(
            x=ex, y=ey, z=ez, mode="lines",
            line=dict(color="#64748b", width=3),
            showlegend=False, hoverinfo="skip",
        ))
    for cx, cy in [(0, 0), (house_l, 0), (house_l, house_w), (0, house_w)]:
        fig.add_trace(go.Scatter3d(
            x=[cx, cx], y=[cy, cy], z=[0, house_h + parapet_h], mode="lines",
            line=dict(color="#64748b", width=3),
            showlegend=False, hoverinfo="skip",
        ))

    # Shade-Free Clear Roof Zone vs Shaded Mumty/Water Tank
    clear_frac = np.clip(clear_pct / 100.0, 0.2, 1.0)
    clear_l = house_l * clear_frac
    z_roof = house_h + 0.08

    fig.add_trace(go.Mesh3d(
        x=[0.3, clear_l - 0.2, clear_l - 0.2, 0.3],
        y=[0.3, 0.3, house_w - 0.3, house_w - 0.3],
        z=[z_roof] * 4,
        i=[0, 0], j=[1, 2], k=[2, 3],
        color="#bbf7d0",
        opacity=0.75,
        name=f"Shade-Free Zone ({int(clear_pct)}%)",
        hoverinfo="name",
    ))

    if clear_frac < 0.96:
        tx0, tx1 = clear_l + 0.3, house_l - 0.4
        ty0, ty1 = house_w * 0.25, house_w * 0.75
        tz1 = house_h + 5.5
        if tx1 > tx0 + 0.8:
            fig.add_trace(go.Mesh3d(
                x=[tx0, tx1, tx1, tx0, tx0, tx1, tx1, tx0],
                y=[ty0, ty0, ty1, ty1, ty0, ty0, ty1, ty1],
                z=[house_h, house_h, house_h, house_h, tz1, tz1, tz1, tz1],
                i=i_idx, j=j_idx, k=k_idx,
                color="#94a3b8",
                opacity=0.90,
                name="Staircase Mumty / Water Tank (Shade)",
                hoverinfo="name",
            ))

    # Individual 540 Wp Tilted Solar Panels
    num_panels = max(1, int(math.ceil((selected_kwp * 1000.0) / 540.0)))
    panel_l = 7.4
    panel_w = 3.7
    tilt_rise = 2.1
    gap = 0.6

    avail_l = max(panel_l + 0.5, clear_l - 0.8)
    avail_w = max(panel_w + 0.5, house_w - 1.0)
    cols = max(1, int(avail_w // (panel_w + gap)))
    rows = max(1, int(math.ceil(num_panels / cols)))
    row_pitch = min(panel_l + 1.4, avail_l / max(1, rows))

    placed = 0
    for r in range(rows):
        for c in range(cols):
            if placed >= num_panels:
                break
            x0 = 0.7 + r * row_pitch
            x1 = min(clear_l - 0.3, x0 + panel_l * 0.88)
            y0 = 0.7 + c * (panel_w + gap)
            y1 = min(house_w - 0.5, y0 + panel_w)
            if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
                continue

            z_low = house_h + 0.5
            z_high = z_low + tilt_rise
            fig.add_trace(go.Mesh3d(
                x=[x0, x1, x1, x0],
                y=[y0, y0, y1, y1],
                z=[z_low, z_high, z_high, z_low],
                i=[0, 0], j=[1, 2], k=[2, 3],
                color="#1d4ed8",
                opacity=0.96,
                name=f"540 Wp Solar Module #{placed + 1}",
                hoverinfo="name",
            ))
            fig.add_trace(go.Scatter3d(
                x=[x0, x1, x1, x0, x0],
                y=[y0, y0, y1, y1, y0],
                z=[z_low, z_high, z_high, z_low, z_low],
                mode="lines",
                line=dict(color="#e0f2fe", width=2),
                showlegend=False, hoverinfo="skip",
            ))
            placed += 1

    fig.update_layout(
        title=(
            f"3D Rooftop Solar Layout: {selected_kwp} kW ({num_panels} × 540 Wp Panels on "
            f"{house_l} ft × {house_w} ft = {int(round(roof_sqft))} sq. ft. Roof)"
        ),
        scene=dict(
            dragmode="turntable",
            xaxis=dict(title="Length (ft)", showgrid=True, zeroline=False, backgroundcolor="#f8fafc"),
            yaxis=dict(title="Width / Breadth (ft)", showgrid=True, zeroline=False, backgroundcolor="#f8fafc"),
            zaxis=dict(title="Height (ft)", range=[0, house_h + 10], showgrid=True, backgroundcolor="#f1f5f9"),
            aspectmode="data",
            camera=dict(
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=-0.1),
                eye=dict(x=1.55, y=-1.65, z=0.95),
            ),
        ),
        margin=dict(l=0, r=0, t=42, b=0),
        height=420,
        showlegend=False,
    )
    return fig


def build_energy_flow_sankey(
    pred_exp_kwh: float,
    pred_sc_kwh: float,
    imp_kwh: float,
) -> go.Figure:
    """Visual energy flow: Rooftop Solar -> Home & Grid, Grid -> Home."""
    pred_total = pred_exp_kwh + pred_sc_kwh
    fig = go.Figure(go.Sankey(
        node=dict(
            pad=22,
            thickness=24,
            line=dict(color="white", width=1.5),
            label=[
                f"Rooftop Solar<br>({pred_total:.1f} kWh)",
                f"Your Home<br>({pred_sc_kwh + imp_kwh:.1f} kWh used)",
                "Utility Grid<br>(Net Meter)",
            ],
            color=["#f59e0b", "#10b981", "#2563eb"],
        ),
        link=dict(
            source=[0, 0, 2],
            target=[1, 2, 1],
            value=[max(pred_sc_kwh, 0.1), max(pred_exp_kwh, 0.1), max(imp_kwh, 0.1)],
            color=[
                "rgba(245, 158, 11, 0.55)",  # Solar -> Home (Self-Consumption)
                "rgba(37, 99, 235, 0.50)",   # Solar -> Grid (Export)
                "rgba(100, 116, 139, 0.45)", # Grid -> Home (Import)
            ],
            customdata=[
                f"Used directly by home (Hidden behind meter): {pred_sc_kwh:.1f} kWh",
                f"Extra solar sent to grid (Bill credit): {pred_exp_kwh:.1f} kWh",
                f"Power pulled from grid (Night/cloudy): {imp_kwh:.1f} kWh",
            ],
            hovertemplate="%{customdata}<extra></extra>",
        ),
    ))
    fig.update_layout(
        title="How Energy Flows Between Your Roof, Home & the Grid",
        height=340,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def build_ml_comparison_figure(
    pred_exp_kwh: float,
    pred_sc_kwh: float,
    actual_gen_kwh: float | None = None,
) -> go.Figure:
    """Clean, easy-to-read stacked bar chart comparing Export + Self-Consumption vs Actual Total Solar."""
    pred_total = pred_exp_kwh + pred_sc_kwh
    fig = go.Figure()

    if actual_gen_kwh is not None:
        categories = ["ML Predicted Solar", "Actual Metered Solar"]
        fig.add_trace(go.Bar(
            name="Grid Export (Seen by Meter)",
            x=[categories[0]],
            y=[pred_exp_kwh],
            text=[f"{pred_exp_kwh:.1f} kWh"],
            textposition="inside",
            marker_color="#2563eb",
        ))
        fig.add_trace(go.Bar(
            name="Self-Consumption (Hidden Behind Meter)",
            x=[categories[0]],
            y=[pred_sc_kwh],
            text=[f"{pred_sc_kwh:.1f} kWh"],
            textposition="inside",
            marker_color="#f59e0b",
        ))
        fig.add_trace(go.Bar(
            name="Actual Total Solar (Ground Truth)",
            x=[categories[1]],
            y=[actual_gen_kwh],
            text=[f"{actual_gen_kwh:.1f} kWh"],
            textposition="outside",
            marker_color="#10b981",
        ))
        title_txt = (
            f"ML Prediction ({pred_total:.1f} kWh) vs Actual Metered Solar ({actual_gen_kwh:.1f} kWh)"
        )
    else:
        fig.add_trace(go.Bar(
            name="Grid Export (Seen by Meter)",
            x=["Estimated Total Solar Generation"],
            y=[pred_exp_kwh],
            text=[f"{pred_exp_kwh:.1f} kWh"],
            textposition="inside",
            marker_color="#2563eb",
        ))
        fig.add_trace(go.Bar(
            name="Self-Consumption (Hidden Behind Meter)",
            x=["Estimated Total Solar Generation"],
            y=[pred_sc_kwh],
            text=[f"{pred_sc_kwh:.1f} kWh"],
            textposition="inside",
            marker_color="#f59e0b",
        ))
        title_txt = (
            f"Total Solar Breakdown: {pred_exp_kwh:.1f} Export + {pred_sc_kwh:.1f} Self-Cons = {pred_total:.1f} kWh"
        )

    fig.update_layout(
        barmode="stack",
        title=title_txt,
        yaxis_title="Electricity (kWh)",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=20, t=75, b=40),
    )
    return fig


# --- Sidebar: Location, Meter Limit, Phase & Engineer Mode ---
with st.sidebar:
    st.header("Your Home Location")
    city = st.selectbox("Select Your City", list(ODISHA_CITIES.keys()), index=0)
    lat, lon = ODISHA_CITIES[city]

    sanctioned_kw = st.number_input(
        "Electricity Meter Limit (kW)",
        min_value=1.0,
        max_value=50.0,
        value=4.0,
        step=0.5,
        help="Your sanctioned load on your DISCOM bill (e.g., 3 kW or 4 kW).",
    )
    supply_phase = st.selectbox("Meter Connection Phase", ["1-Phase", "3-Phase"], index=0)
    apply_subsidy = st.checkbox("Include PM-Surya Ghar Govt. Subsidy", value=True)

    st.divider()
    engineer_mode = st.toggle("⚙️ Engineer & Judge Mode", value=False)

    metering_mode = "net_metering"
    export_rate = 2.80
    self_use_ratio = 0.45
    capex_per_kwp = 55000.0
    tariff_esc = 0.04

    if engineer_mode:
        st.subheader("1. Local ML Calibration (Train)")
        train_up = st.file_uploader("Browse Train Data (.parquet or .csv)", type=["parquet", "csv"], key="tr")
        if train_up and st.button("Train Dual-Target ML Model"):
            with st.spinner("Training Solar Gen & Gross Cons GBDTs..."):
                m = train_and_evaluate(train_up)
            st.success(f"Solar WAPE: {m['hybrid_wape']} vs Physics: {m['physics_wape']} | MAE: {m['hybrid_mae_kwh']} kWh")

        st.subheader("2. Stage 2 Test Predictions")
        team_id = st.text_input("Team ID", value="TEAM01")
        test_up = st.file_uploader("Browse Test Data (.parquet or .csv)", type=["parquet", "csv"], key="te")
        if test_up and st.button("Generate Stage 2 CSV"):
            out_csv = generate_s5_submission(test_up, team_id=team_id)
            with open(out_csv, "rb") as f:
                st.download_button(f"Download {out_csv}", f, file_name=out_csv, mime="text/csv")

        st.subheader("3. OERC Policy & Financial Assumptions")
        st.caption("OERC FY 2026-27 LT Domestic Slabs (₹2.90 / ₹4.70 / ₹5.70 / ₹6.10) + ₹20/kW + 4% Duty on Energy.")
        metering_mode = st.selectbox("OERC Metering Mode", ["net_metering", "net_billing"], index=0)
        export_rate = st.number_input("Year-End / APPC Export Rate (₹/kWh)", value=2.80, step=0.10)
        self_use_ratio = st.slider("Assumed Daytime Self-Consumption (%)", 20, 80, 45) / 100.0
        capex_per_kwp = st.number_input("Installed Cost (₹/kWp)", value=55000.0, step=1000.0)
        tariff_esc = st.slider("Annual Retail Tariff Escalation (%)", 0.0, 8.0, 4.0, 0.5) / 100.0

# --- Main Interface ---
st.title("SolarLens Odisha — Honest Rooftop Solar Calculator")
st.caption("Physics-calibrated monthly solar yield (P10–P50–P90) & OERC FY 2026–27 tariff simulator")

tab_home, tab_ml = st.tabs([
    "🏠 Homeowner Calculator (3D Rooftop & ROI)",
    "📊 Utility / ML View (Net-Metering Breakdown)",
])

with tab_home:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Your Roof Space")
        roof_input_mode = st.radio(
            "How would you like to enter your roof size?",
            ["Length & Breadth (ft)", "Total Roof Area (sq. ft.)"],
            horizontal=True,
        )

        if roof_input_mode == "Length & Breadth (ft)":
            r_c1, r_c2 = st.columns(2)
            with r_c1:
                roof_length_ft = st.number_input("Roof Length (ft)", min_value=10.0, max_value=200.0, value=35.0, step=1.0)
            with r_c2:
                roof_breadth_ft = st.number_input("Roof Breadth (ft)", min_value=10.0, max_value=200.0, value=25.0, step=1.0)
            roof_sqft = round(roof_length_ft * roof_breadth_ft, 1)
        else:
            roof_sqft = float(st.number_input("Total Roof Area (sq. ft.)", min_value=100, max_value=10000, value=875, step=25))
            side_ft = math.sqrt(max(100.0, roof_sqft))
            roof_length_ft = round(side_ft * 1.15, 1)
            roof_breadth_ft = round(side_ft / 1.15, 1)

        clear_pct = st.slider("Shade-Free Clear Roof (%)", 20, 100, 70)
        usable_sqft = roof_sqft * (clear_pct / 100.0)
        max_roof_kwp = round(usable_sqft / 90.0, 2)
        st.info(
            f"Total Roof: **{int(round(roof_sqft))} sq. ft.** ({roof_length_ft} ft × {roof_breadth_ft} ft) | "
            f"Usable Roof: **{int(round(usable_sqft))} sq. ft.** → Supports up to **{max_roof_kwp} kW**"
        )

    with col2:
        st.subheader("2. Your Monthly Electricity Bills")
        summer_bill = st.number_input("Peak Summer Monthly Bill (₹)", min_value=300, max_value=50000, value=3200, step=100)
        winter_bill = st.number_input("Winter Monthly Bill (₹)", min_value=200, max_value=30000, value=1600, step=100)

        summer_kwh = rupees_to_kwh(summer_bill, sanctioned_kw)
        winter_kwh = rupees_to_kwh(winter_bill, sanctioned_kw)
        norm_w = (SEASONAL_WEIGHTS - SEASONAL_WEIGHTS.min()) / (SEASONAL_WEIGHTS.max() - SEASONAL_WEIGHTS.min())
        monthly_demand = [round(winter_kwh + w * (summer_kwh - winter_kwh), 1) for w in norm_w]
        annual_demand_kwh = sum(monthly_demand)

    # 3-Way Physical & Economic Sizing Cap (plus Phase limit awareness)
    psh_12 = fetch_nasa_monthly_psh(lat, lon)
    yield_per_kwp_yr = sum(predict_monthly_quantiles(1.0, sanctioned_kw, lat, lon, psh_12, phase=supply_phase)["p50"])
    bill_optimal_kwp = round(annual_demand_kwh / max(yield_per_kwp_yr, 1.0), 2)

    recommended_kwp = round(min(max_roof_kwp, bill_optimal_kwp, sanctioned_kw), 2)
    limiting_reasons = []
    if recommended_kwp == max_roof_kwp:
        limiting_reasons.append("your clear roof space")
    if recommended_kwp == bill_optimal_kwp:
        limiting_reasons.append("your household electricity usage")
    if recommended_kwp == sanctioned_kw:
        limiting_reasons.append("your electricity meter limit")

    selected_kwp = st.slider(
        f"Recommended Solar Size: {recommended_kwp} kW (Adjust if you want a smaller or larger system)",
        min_value=1.0,
        max_value=float(max(1.0, round(max(max_roof_kwp, sanctioned_kw), 1))),
        value=float(max(1.0, recommended_kwp)),
        step=0.1,
    )

    if supply_phase == "1-Phase" and selected_kwp > 5.0:
        st.warning("Odisha DISCOMs typically cap single-phase rooftop solar connections at 5 kW. Consider upgrading to a 3-Phase connection for systems above 5 kW.")

    # Interactive 3D House & Rooftop Solar Panel Layout
    st.plotly_chart(
        build_3d_house_solar_figure(roof_length_ft, roof_breadth_ft, clear_pct, selected_kwp),
        use_container_width=True,
    )

    # Forecast & Financial Simulation
    q_res = predict_monthly_quantiles(selected_kwp, sanctioned_kw, lat, lon, psh_12, phase=supply_phase)
    sim_p50 = simulate_annual_bill_savings(monthly_demand, q_res["p50"], sanctioned_kw, metering_mode, export_rate, self_use_ratio)
    sim_p10 = simulate_annual_bill_savings(monthly_demand, q_res["p10"], sanctioned_kw, metering_mode, export_rate, self_use_ratio)
    sim_p90 = simulate_annual_bill_savings(monthly_demand, q_res["p90"], sanctioned_kw, metering_mode, export_rate, self_use_ratio)

    cf_p50 = run_25_year_cashflow(selected_kwp, capex_per_kwp, apply_subsidy, sim_p50["annual_savings_rs"], tariff_esc)

    st.divider()
    st.subheader("3. Your Honest Solar Estimate")
    reason_txt = " & ".join(limiting_reasons) if limiting_reasons else "your custom slider selection"
    st.info(
        f"💡 **Bottom Line:** A **{selected_kwp} kW** solar system fits your home (limited by {reason_txt}). "
        f"After an estimated **₹{cf_p50['subsidy']:,}** government subsidy, your final cost is about **₹{cf_p50['net_capex']:,}**. "
        f"It is projected to cut your electricity bill by roughly **₹{int(round(sim_p50['annual_savings_rs'])):,}/year** "
        f"and pay for itself in around **{cf_p50['payback_years']} years**."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Your Final Cost", f"₹{cf_p50['net_capex']:,}", f"Govt. Subsidy: -₹{cf_p50['subsidy']:,}")
    m2.metric("Yearly Bill Savings", f"₹{int(round(sim_p50['annual_savings_rs'])):,}/yr", f"Down from ₹{int(round(sim_p50['annual_baseline_rs'])):,}/yr")
    m3.metric("Time to Recover Cost", f"{cf_p50['payback_years']} Years", "Estimated payback period")
    m4.metric("25-Yr IRR & Net Profit", f"{cf_p50['irr_pct']}% IRR", f"Profit: ₹{cf_p50['total_25yr_net_gain']:,}")

    # Monthly Generation vs Demand Chart
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Electricity You Use (Units)", x=MONTH_NAMES, y=monthly_demand, marker_color="#334155"))
    fig.add_trace(go.Bar(name="Solar Used Directly by Home", x=MONTH_NAMES, y=sim_p50["self_consumed_kwh"], marker_color="#f59e0b"))
    fig.add_trace(go.Bar(name="Extra Solar Sent to Grid (Bill Credit)", x=MONTH_NAMES, y=sim_p50["exported_kwh"], marker_color="#10b981"))
    fig.update_layout(barmode="group", title="How Your Solar Covers Your Monthly Electricity Use", yaxis_title="Electricity Units (kWh)", height=360)
    st.plotly_chart(fig, use_container_width=True)

    # 5-Scenario Stress-Test Sensitivity Table
    st.subheader("4. Honest Financial Stress-Test Scenarios")
    rows = []
    for label, sav_val, esc_val, sub_flag in [
        ("Base Case (P50 Typical Weather + Net Metering + 4% Escalation)", sim_p50["annual_savings_rs"], 0.04, apply_subsidy),
        ("Stress 1: 0% Tariff Escalation (Flat Tariff for 25 Years)", sim_p50["annual_savings_rs"], 0.00, apply_subsidy),
        ("Stress 2: Cloudy / Soiling P10 Yield + 2% Escalation", sim_p10["annual_savings_rs"], 0.02, apply_subsidy),
        ("Stress 3: High Sun P90 Yield + 5% Escalation", sim_p90["annual_savings_rs"], 0.05, apply_subsidy),
        ("Stress 4: No Government Subsidy (Full Upfront Capex)", sim_p50["annual_savings_rs"], 0.04, False),
    ]:
        res = run_25_year_cashflow(selected_kwp, capex_per_kwp, sub_flag, sav_val, esc_val)
        rows.append({
            "Scenario": label,
            "Net Cost (₹)": f"₹{res['net_capex']:,}",
            "Year-1 Savings (₹)": f"₹{int(round(sav_val)):,}",
            "Payback": f"{res['payback_years']} yrs",
            "25-Yr IRR": f"{res['irr_pct']}%",
            "25-Yr Net Gain": f"₹{res['total_25yr_net_gain']:,}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Next Steps to Apply & Named Public Sources
    st.divider()
    c_next, c_src = st.columns(2)
    with c_next:
        st.subheader("5. Next Steps to Apply (Odisha DISCOMs)")
        st.markdown(
            f"""
            1. **Check Sanctioned Load ({sanctioned_kw} kW):** Ensure your requested **{selected_kwp} kW** solar capacity does not exceed your sanctioned load (or apply for load enhancement online with TPCODL / TPSODL / TPNODL / TPWODL).
            2. **Register on National Portal:** Apply at **[pmsuryaghar.gov.in](https://pmsuryaghar.gov.in)** using your 12-digit Odisha DISCOM Consumer Number for technical feasibility approval.
            3. **Select Empaneled Vendor & Net Meter:** Install BIS-certified modules through an Odisha DISCOM-empaneled vendor, complete bi-directional net-meter testing, and receive Direct Benefit Transfer (DBT) subsidy (**₹{cf_p50['subsidy']:,}**).
            """
        )

    with c_src:
        st.subheader("6. Public Data Sources & Assumptions")
        st.markdown(
            """
            * **Solar Irradiance:** NASA POWER Climatology (`ALLSKY_SFC_SW_DWN`), tilted for Odisha latitude (~20°N) with baseline Performance Ratio `PR₀ = 0.77`.
            * **Electricity Tariff & Net Metering:** Odisha Electricity Regulatory Commission (OERC) Retail Supply Tariff Order (FY 2026–27 LT Domestic slabs: `₹2.90 / ₹4.70 / ₹5.70 / ₹6.10/kWh`, `₹20/kW` fixed charge, `4%` duty on energy) & OERC Net-Metering Regulations.
            * **Central Financial Assistance (Subsidy):** MNRE *PM-Surya Ghar: Muft Bijli Yojana* residential subsidy slabs (`₹30,000/kW` up to 2 kW; `₹18,000/kW` for 2–3 kW; capped at `₹78,000` above 3 kW).
            * **System Cost Benchmark:** MNRE / DISCOM benchmark residential installed cost (`₹55,000/kWp` default; editable in Engineer Mode).
            """
        )

with tab_ml:
    st.subheader("Live ML Net-Metering Breakdown")
    st.caption(
        "Upload any billing file (`.parquet` or `.csv`) to inspect how the ML model estimates hidden "
        "behind-the-meter Self-Consumption and compares `Export + Self-Consumption` against actual solar generation."
    )

    model_file = "solar_quantile_model.joblib"
    actual_gen = None

    uploaded_eval = st.file_uploader(
        "Browse Utility Billing File (.parquet or .csv)",
        type=["parquet", "csv"],
        key="ml_tab_upload",
    )

    if uploaded_eval is not None:
        raw_df = read_any_table(uploaded_eval)
        if "tot_sol_gen_units_kwh" in raw_df.columns:
            active_df = raw_df[raw_df["tot_sol_gen_units_kwh"] > 10].dropna(
                subset=["tot_exp_units_kwh", "tot_imp_units_kwh", "sol_inst_pack", "pstng_date_new"]
            ).reset_index(drop=True)
        else:
            active_df = raw_df.dropna(
                subset=["tot_exp_units_kwh", "tot_imp_units_kwh", "sol_inst_pack", "pstng_date_new"]
            ).reset_index(drop=True)

        if len(active_df) == 0:
            st.error("No valid rows found in the uploaded file.")
            st.stop()

        row_idx = st.number_input(
            f"Enter Row Number (0 to {len(active_df) - 1})",
            min_value=0,
            max_value=len(active_df) - 1,
            value=0,
            step=1,
            key="ml_row_idx",
        )
        sample_row = active_df.iloc[[int(row_idx)]].copy()

        ml_kwp = float(sample_row["sol_inst_pack"].iloc[0])
        ml_exp = float(sample_row["tot_exp_units_kwh"].iloc[0])
        ml_imp = float(sample_row["tot_imp_units_kwh"].iloc[0])
        ml_month = pd.to_datetime(sample_row["pstng_date_new"].iloc[0]).month
        if "tot_sol_gen_units_kwh" in sample_row.columns and pd.notna(sample_row["tot_sol_gen_units_kwh"].iloc[0]):
            actual_gen = float(sample_row["tot_sol_gen_units_kwh"].iloc[0])

        c_info = st.columns(4)
        c_info[0].metric("Installed Solar", f"{ml_kwp:.2f} kWp")
        c_info[1].metric("Billing Month", MONTH_NAMES[ml_month - 1])
        c_info[2].metric("Metered Grid Export", f"{ml_exp:.1f} kWh")
        c_info[3].metric("Metered Grid Import", f"{ml_imp:.1f} kWh")
    else:
        st.info("No file uploaded yet — enter sample values below, or browse a `.parquet` / `.csv` file above.")
        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            ml_kwp = st.number_input("Installed Solar (kWp)", min_value=1.0, max_value=20.0, value=float(recommended_kwp), step=0.5, key="ml_kwp")
        with mc2:
            ml_month = st.selectbox("Billing Month", list(range(1, 13)), index=3, format_func=lambda m: MONTH_NAMES[m - 1], key="ml_m")
        with mc3:
            ml_exp = st.number_input("Metered Grid Export (kWh)", min_value=0.0, max_value=5000.0, value=140.0, step=10.0, key="ml_exp")
        with mc4:
            ml_imp = st.number_input("Metered Grid Import (kWh)", min_value=0.0, max_value=5000.0, value=180.0, step=10.0, key="ml_imp")

        sample_row = pd.DataFrame([{
            "cons_code": "DEMO_CONSUMER",
            "pstng_date_new": f"2026-{ml_month:02d}-15",
            "sol_inst_pack": ml_kwp,
            "sanc_load": max(ml_kwp, sanctioned_kw),
            "tot_exp_units_kwh": ml_exp,
            "tot_imp_units_kwh": ml_imp,
            "bill_days": 30.0,
        }])

    if os.path.exists(model_file):
        ml_model = joblib.load(model_file)
        exp_val, prob_act, sc_val = ml_model.predict_components(sample_row)
        pred_exp = float(exp_val[0])
        pred_sc = float(sc_val[0]) if (pred_exp > 0 or prob_act[0] >= 0.50) else 0.0
        p_active = float(prob_act[0])
        source_label = "Live `UpgradedNetMeteringForecaster` (`solar_quantile_model.joblib`)"
    else:
        pred_exp = float(ml_exp)
        pred_sc = round(max(0.0, ml_exp * (self_use_ratio / max(1.0 - self_use_ratio, 0.1))), 1)
        p_active = 1.0 if ml_exp > 0 else 0.45
        source_label = "Physics conservation estimate (train/load `solar_quantile_model.joblib` in Engineer Mode for live ML)"

    st.info(f"**Model Source:** {source_label} | **Inverter Active Probability:** `{p_active:.2f}`")

    pred_total = pred_exp + pred_sc
    if actual_gen is not None:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Metered Grid Export", f"{pred_exp:.1f} kWh")
        k2.metric("ML Self-Consumption", f"{pred_sc:.1f} kWh", "Hidden behind meter")
        k3.metric("Predicted Total Solar Gen", f"{pred_total:.1f} kWh", "Export + Self-Cons")
        err = pred_total - actual_gen
        k4.metric("Actual Metered Solar Gen", f"{actual_gen:.1f} kWh", f"Error: {err:+.1f} kWh")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Metered Grid Export", f"{pred_exp:.1f} kWh")
        k2.metric("Estimated Self-Consumption", f"{pred_sc:.1f} kWh", "Hidden behind meter")
        k3.metric("Predicted Total Solar Gen", f"{pred_total:.1f} kWh", "Export + Self-Cons")

    st.plotly_chart(
        build_energy_flow_sankey(pred_exp, pred_sc, ml_imp),
        use_container_width=True,
    )
    st.plotly_chart(
        build_ml_comparison_figure(pred_exp, pred_sc, actual_gen_kwh=actual_gen),
        use_container_width=True,
    )
