"""
financial_model.py  (v2)
------------------------
Techno-economic model for the hybrid system.

What v2 adds over v1:
  * Battery cost is INCLUDED in the system LCOE (v1 omitted it - a bug).
  * Battery replacement (year 12) is part of the NPV/IRR cash flows.
  * Opex inflation, variable O&M, land lease.
  * Corporate income tax with straight-line depreciation and loss carry-forward.
  * Two energy values: load served (avoided grid tariff) vs surplus exported (lower price).
  * Pre-tax and after-tax IRR, payback period.

All figures are nominal USD and are ASSUMPTIONS for screening purposes
(IRENA / NREL ATB-style benchmarks), not vendor quotes.
"""

import numpy as np
from scipy.optimize import brentq

COST_ASSUMPTIONS = {
    # --- CAPEX ---
    "solar_capex_per_mw": 650_000,
    "wind_capex_per_mw": 1_150_000,
    "battery_capex_per_mwh": 280_000,
    "grid_connection_per_mw": 60_000,       # applied to solar+wind MW
    # --- Fixed OPEX (labour, maintenance, insurance), USD per year ---
    "solar_opex_per_mw_yr": 9_000,
    "wind_opex_per_mw_yr": 28_000,
    "battery_opex_per_mwh_yr": 5_000,
    "land_lease_per_mw_yr": 2_000,
    # --- Variable O&M, USD per MWh generated ---
    "solar_var_om_per_mwh": 0.5,
    "wind_var_om_per_mwh": 3.0,
    # --- Finance & macro ---
    "discount_rate": 0.08,                  # nominal after-tax WACC
    "project_lifetime_yr": 25,
    "opex_inflation": 0.03,
    "tariff_escalation": 0.02,
    "tax_rate": 0.225,                      # Egyptian corporate income tax
    "depreciation_years": 20,
    # --- Battery ---
    "battery_lifetime_yr": 12,
    "battery_replacement_cost_factor": 0.60,  # replacement costs 60% of today's price
    # --- Degradation ---
    "degradation_solar": 0.005,
    "degradation_wind": 0.003,
    # --- Energy value ---
    "export_price_per_mwh": 35,             # value of surplus sold to grid
}


def _pv(values, rate):
    """Present value of a list of cash flows where values[0] is year 0."""
    values = np.asarray(values, dtype=float)
    return np.sum(values / (1 + rate) ** np.arange(len(values)))


def npv(discount_rate, cash_flows):
    return _pv(cash_flows, discount_rate)


def irr(cash_flows):
    """IRR via Brent root-finding on NPV(r)=0. Returns nan if no sign change."""
    cfs = np.asarray(cash_flows, dtype=float)
    f = lambda r: np.sum(cfs / (1 + r) ** np.arange(len(cfs)))
    try:
        return brentq(f, -0.9, 1.0)
    except ValueError:
        return float("nan")


def lcoe(capex, opex_annual, annual_energy_mwh, discount_rate, lifetime_yr,
         degradation=0.0):
    """Simple standalone LCOE (flat opex) used for single-technology figures."""
    years = np.arange(1, lifetime_yr + 1)
    df = 1 / (1 + discount_rate) ** years
    energy_t = annual_energy_mwh * (1 - degradation) ** (years - 1)
    return (capex + np.sum(opex_annual * df)) / np.sum(energy_t * df)


def system_financials(solar_mw, wind_mw, battery_mwh, annual_solar_mwh,
                      annual_wind_mwh, avoided_energy_cost_per_mwh,
                      annual_served_mwh=None, annual_export_mwh=None,
                      assumptions=None):
    """
    Full multi-year cash-flow model.

    annual_served_mwh : energy delivered to the load (valued at avoided tariff)
    annual_export_mwh : surplus sold to grid (valued at export price)
    If these are None, all generation is assumed sold at the avoided tariff.
    """
    a = assumptions or COST_ASSUMPTIONS
    N = a["project_lifetime_yr"]
    r = a["discount_rate"]
    gen = annual_solar_mwh + annual_wind_mwh

    if annual_served_mwh is None:
        annual_served_mwh, annual_export_mwh = gen, 0.0
    annual_export_mwh = annual_export_mwh or 0.0
    delivered = annual_served_mwh + annual_export_mwh

    # ---------------- CAPEX ----------------
    capex_solar = solar_mw * a["solar_capex_per_mw"]
    capex_wind = wind_mw * a["wind_capex_per_mw"]
    capex_batt = battery_mwh * a["battery_capex_per_mwh"]
    capex_grid = (solar_mw + wind_mw) * a["grid_connection_per_mw"]
    total_capex = capex_solar + capex_wind + capex_batt + capex_grid
    repl_capex = capex_batt * a["battery_replacement_cost_factor"]
    repl_year = a["battery_lifetime_yr"]

    # ---------------- Yearly vectors (t = 1..N) ----------------
    t = np.arange(1, N + 1)
    infl = (1 + a["opex_inflation"]) ** (t - 1)
    esc = (1 + a["tariff_escalation"]) ** (t - 1)

    # blended degradation weighted by generation share
    if gen > 0:
        deg = (annual_solar_mwh * a["degradation_solar"]
               + annual_wind_mwh * a["degradation_wind"]) / gen
    else:
        deg = 0.0
    output_factor = (1 - deg) ** (t - 1)

    fixed_opex0 = (solar_mw * a["solar_opex_per_mw_yr"]
                   + wind_mw * a["wind_opex_per_mw_yr"]
                   + battery_mwh * a["battery_opex_per_mwh_yr"]
                   + (solar_mw + wind_mw) * a["land_lease_per_mw_yr"])
    var_opex0 = (annual_solar_mwh * a["solar_var_om_per_mwh"]
                 + annual_wind_mwh * a["wind_var_om_per_mwh"])
    # fixed part does not scale with output; variable part does
    opex_t = fixed_opex0 * infl + var_opex0 * output_factor * infl

    revenue_t = (annual_served_mwh * avoided_energy_cost_per_mwh
                 + annual_export_mwh * a["export_price_per_mwh"]) * output_factor * esc

    repl_t = np.zeros(N)
    if battery_mwh > 0 and repl_year < N:
        repl_t[repl_year - 1] = repl_capex

    # ---------------- Tax (straight-line depreciation, loss carry-forward) ----------------
    dep_t = np.zeros(N)
    dep_t[:a["depreciation_years"]] += total_capex / a["depreciation_years"]
    if repl_capex > 0 and repl_year < N:
        rem = N - repl_year
        dep_t[repl_year:] += repl_capex / rem

    taxable = revenue_t - opex_t - dep_t
    tax_t = np.zeros(N)
    loss_cf = 0.0
    for i in range(N):
        income = taxable[i] - loss_cf
        if income > 0:
            tax_t[i] = income * a["tax_rate"]
            loss_cf = 0.0
        else:
            loss_cf = -income

    # ---------------- Cash flows ----------------
    pre_tax_cf = np.concatenate([[-total_capex], revenue_t - opex_t - repl_t])
    after_tax_cf = np.concatenate([[-total_capex], revenue_t - opex_t - repl_t - tax_t])

    # ---------------- LCOE (system, battery INCLUDED) ----------------
    df = 1 / (1 + r) ** t
    pv_costs = total_capex + np.sum((opex_t + repl_t) * df)
    pv_energy = np.sum(delivered * output_factor * df)
    system_lcoe = pv_costs / pv_energy if pv_energy > 0 else float("nan")

    # Net cost of SERVED energy: costs minus export credits, divided by energy that
    # actually serves the load. This is the right objective for sizing a system to a
    # load - plain LCOE rewards overbuilding because surplus MWh dilute the cost.
    export_rev_t = annual_export_mwh * a["export_price_per_mwh"] * output_factor * esc
    pv_served = np.sum(annual_served_mwh * output_factor * df)
    served_lcoe = ((pv_costs - np.sum(export_rev_t * df)) / pv_served
                   if pv_served > 0 else float("nan"))

    # standalone single-technology LCOEs (for reference)
    lcoe_solar = (lcoe(capex_solar + solar_mw * a["grid_connection_per_mw"],
                       solar_mw * (a["solar_opex_per_mw_yr"] + a["land_lease_per_mw_yr"])
                       + annual_solar_mwh * a["solar_var_om_per_mwh"],
                       annual_solar_mwh, r, N, a["degradation_solar"])
                  if solar_mw > 0 else 0)
    lcoe_wind = (lcoe(capex_wind + wind_mw * a["grid_connection_per_mw"],
                      wind_mw * (a["wind_opex_per_mw_yr"] + a["land_lease_per_mw_yr"])
                      + annual_wind_mwh * a["wind_var_om_per_mwh"],
                      annual_wind_mwh, r, N, a["degradation_wind"])
                 if wind_mw > 0 else 0)

    # Battery LCOS (initial + replacement capex + opex over throughput)
    if battery_mwh > 0:
        batt_cost_pv = capex_batt + repl_capex / (1 + r) ** repl_year
        throughput = battery_mwh * 0.8 * 365
        lcos = lcoe(batt_cost_pv, battery_mwh * a["battery_opex_per_mwh_yr"],
                    throughput, r, N)
    else:
        lcos = 0

    # Payback (after-tax, undiscounted)
    cum = np.cumsum(after_tax_cf)
    pay_idx = np.where(cum >= 0)[0]
    payback = float(pay_idx[0]) if len(pay_idx) else float("nan")

    return {
        "capex_total_usd": total_capex,
        "opex_year1_usd": float(opex_t[0]),
        "lcoe_solar_usd_mwh": lcoe_solar,
        "lcoe_wind_usd_mwh": lcoe_wind,
        "blended_lcoe_usd_mwh": system_lcoe,     # key name kept for compatibility
        "served_lcoe_usd_mwh": served_lcoe,
        "lcos_usd_mwh": lcos,
        "npv_usd": npv(r, after_tax_cf),          # after-tax
        "irr_pct": irr(after_tax_cf) * 100,       # after-tax
        "irr_pretax_pct": irr(pre_tax_cf) * 100,
        "payback_yr": payback,
        "total_tax_usd": float(tax_t.sum()),
        "after_tax_cash_flows": after_tax_cf,
    }


if __name__ == "__main__":
    res = system_financials(10, 10, 20, 17857, 28074, 65,
                            annual_served_mwh=40000, annual_export_mwh=5000)
    for k, v in res.items():
        if k != "after_tax_cash_flows":
            print(f"{k}: {v:,.2f}")
