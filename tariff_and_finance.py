import numpy as np

# Official OERC FY 2026-27 LT Domestic Retail Supply Tariff Slabs
# Verified against physical TPSODL receipt (265 units -> Energy Chg Rs 1220.50)
OERC_DOMESTIC_SLABS_FY27 = [
    (50, 2.90),            # 0 - 50 units: Rs 2.90/kWh
    (150, 4.70),           # 51 - 200 units: Rs 4.70/kWh
    (200, 5.70),           # 201 - 400 units: Rs 5.70/kWh
    (float("inf"), 6.10),  # > 400 units: Rs 6.10/kWh
]
OERC_FIXED_CHARGE_PER_KW = 20.0  # Verified Rs 20/kW/month (3 kW load -> Rs 60.00)
ODISHA_ELECTRICITY_DUTY = 0.04   # Verified 4.00% levied on Energy Charge only


def calculate_odisha_domestic_bill(units_kwh: float, sanctioned_kw: float = 4.0) -> float:
    """Computes monthly LT domestic electricity bill (INR) matching live TPSODL billing logic."""
    units = max(0.0, float(units_kwh))
    energy_charge = 0.0
    rem = units
    for slab_width, rate in OERC_DOMESTIC_SLABS_FY27:
        take = min(rem, slab_width)
        energy_charge += take * rate
        rem -= take
        if rem <= 0:
            break

    fixed_charge = max(1.0, float(sanctioned_kw)) * OERC_FIXED_CHARGE_PER_KW
    elec_duty = energy_charge * ODISHA_ELECTRICITY_DUTY
    return round(energy_charge + fixed_charge + elec_duty, 2)


def rupees_to_kwh(bill_rs: float, sanctioned_kw: float = 4.0) -> float:
    """Inverts monthly rupee bill to estimated kWh demand using verified TPSODL bill formula."""
    target = max(0.0, float(bill_rs))
    low, high = 0.0, 5000.0
    for _ in range(45):
        mid = 0.5 * (low + high)
        if calculate_odisha_domestic_bill(mid, sanctioned_kw) < target:
            low = mid
        else:
            high = mid
    return round(0.5 * (low + high), 1)


def pm_surya_ghar_subsidy(kwp: float, apply_subsidy: bool = True) -> int:
    """PM-Surya Ghar: Muft Bijli Yojana residential subsidy (capped at Rs 78,000 >= 3 kW)."""
    if not apply_subsidy or kwp <= 0:
        return 0
    if kwp <= 2.0:
        return int(round(kwp * 30000))
    elif kwp < 3.0:
        return int(round(60000 + (kwp - 2.0) * 18000))
    return 78000


def simulate_annual_bill_savings(
    monthly_demand_kwh: list,
    monthly_gen_kwh: list,
    sanctioned_kw: float = 4.0,
    metering_mode: str = "net_metering",
    export_rate: float = 2.80,
    self_consumption_ratio: float = 0.45,
) -> dict:
    """
    Simulates 12-month OERC Net Metering (monthly kWh rollover) or Net Billing (instant APPC export)
    under OERC (Grid Interactive Distributed Renewable Energy Sources) Regulations, 2026
    (Notification No. 1682-OERC/RA/RCO-DRES-43/2026, Gazette No. 5218 dated 20.11.2026).
    """
    baseline_bills, solar_bills, self_consumed_list, exported_list = [], [], [], []
    banked_kwh = 0.0

    for dem, gen in zip(monthly_demand_kwh, monthly_gen_kwh):
        baseline_bills.append(calculate_odisha_domestic_bill(dem, sanctioned_kw))
        direct_self = min(dem, gen * self_consumption_ratio)
        rem_dem = max(0.0, dem - direct_self)
        surplus_gen = max(0.0, gen - direct_self)

        self_consumed_list.append(round(direct_self, 1))
        exported_list.append(round(surplus_gen, 1))

        if metering_mode == "net_metering":
            available_credit = banked_kwh + surplus_gen
            offset_kwh = min(rem_dem, available_credit)
            net_import = max(0.0, rem_dem - offset_kwh)
            banked_kwh = max(0.0, available_credit - offset_kwh)
            new_bill = calculate_odisha_domestic_bill(net_import, sanctioned_kw)
        else:
            gross_import_bill = calculate_odisha_domestic_bill(rem_dem, sanctioned_kw)
            export_credit_rs = surplus_gen * export_rate
            min_fixed = max(1.0, float(sanctioned_kw)) * OERC_FIXED_CHARGE_PER_KW
            new_bill = max(min_fixed, gross_import_bill - export_credit_rs)

        solar_bills.append(round(new_bill, 2))

    year_end_credit_rs = banked_kwh * export_rate if metering_mode == "net_metering" else 0.0
    annual_base = sum(baseline_bills)
    annual_solar = max(0.0, sum(solar_bills) - year_end_credit_rs)
    annual_savings = max(0.0, annual_base - annual_solar)

    return {
        "annual_baseline_rs": round(annual_base, 2),
        "annual_solar_bill_rs": round(annual_solar, 2),
        "annual_savings_rs": round(annual_savings, 2),
        "self_consumed_kwh": self_consumed_list,
        "exported_kwh": exported_list,
        "banked_end_kwh": round(banked_kwh, 1),
    }


def compute_irr(cashflows: list) -> float:
    """Computes Internal Rate of Return (%) via bisection."""
    if cashflows[0] >= 0 or sum(cashflows[1:]) <= abs(cashflows[0]):
        return 0.0
    low, high = -0.5, 2.0
    for _ in range(80):
        mid = 0.5 * (low + high)
        npv = sum(cf / ((1.0 + mid) ** t) for t, cf in enumerate(cashflows))
        if npv > 0:
            low = mid
        else:
            high = mid
    return round(0.5 * (low + high) * 100.0, 2)


def run_25_year_cashflow(
    kwp: float,
    capex_per_kwp: float,
    apply_subsidy: bool,
    year1_savings_rs: float,
    tariff_escalation: float = 0.04,
    degradation: float = 0.005,
    om_pct: float = 0.01,
) -> dict:
    """25-year cash flow model with configurable tariff escalation."""
    gross_capex = int(round(kwp * capex_per_kwp))
    subsidy = pm_surya_ghar_subsidy(kwp, apply_subsidy)
    net_capex = max(0, gross_capex - subsidy)

    cashflows = [-float(net_capex)]
    schedule = []
    cum_cf = -float(net_capex)
    payback_yr = None

    for yr in range(1, 26):
        deg_factor = (1.0 - degradation) ** (yr - 1)
        esc_factor = (1.0 + tariff_escalation) ** (yr - 1)
        gross_sav = year1_savings_rs * deg_factor * esc_factor
        om_cost = gross_capex * om_pct * ((1.03) ** (yr - 1))
        inv_rep = (0.15 * gross_capex) if yr == 11 else 0.0
        net_cf = gross_sav - om_cost - inv_rep
        prev_cum = cum_cf
        cum_cf += net_cf
        cashflows.append(net_cf)

        if payback_yr is None and cum_cf >= 0:
            frac = abs(prev_cum) / max(net_cf, 1.0)
            payback_yr = round((yr - 1) + frac, 1)

        schedule.append({
            "Year": yr,
            "Bill Savings (₹)": round(gross_sav, 0),
            "O&M + Inverter (₹)": round(om_cost + inv_rep, 0),
            "Net Cash Flow (₹)": round(net_cf, 0),
            "Cumulative (₹)": round(cum_cf, 0),
        })

    return {
        "gross_capex": gross_capex,
        "subsidy": subsidy,
        "net_capex": net_capex,
        "payback_years": payback_yr if payback_yr is not None else ">25",
        "irr_pct": compute_irr(cashflows),
        "total_25yr_net_gain": int(round(cum_cf)),
        "schedule": schedule,
    }