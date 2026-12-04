"""
optimizer.py (v2)
-----------------
Finds the solar/wind/battery mix that MINIMIZES the net levelized cost of served energy (battery included, export credits netted) subject to a minimum demand-coverage ratio.

Improvements over v1:
  * Wider bounds (battery up to 200 MWh) so the result is not a boundary artifact.
  * Multi-start Nelder-Mead to reduce the risk of a poor local optimum.
  * Reports whether any variable sits on its bound.
"""

import numpy as np
from scipy.optimize import minimize

from data_generator import generate_site_data
from solar_model import solar_power_output
from wind_model import wind_farm_output
from battery_model import simulate_battery
from financial_model import system_financials

BOUNDS = ((0, 150), (0, 100), (0, 300))   # solar MW, wind MW, battery MWh
EXPORT_PRICE_KEY = "export_price_per_mwh"


def evaluate_configuration(x, resource_data, demand_mw, avoided_cost,
                           min_coverage=0.90, penalty_weight=500, assumptions=None):
    """Return (objective, coverage, financials) for configuration x."""
    solar_mw, wind_mw, battery_mwh = [max(float(v), 0.0) for v in x]

    solar = solar_power_output(resource_data["ghi_w_m2"], resource_data["temp_c"], solar_mw)
    wind = wind_farm_output(resource_data["wind_speed_ms"], wind_mw)
    dispatch = simulate_battery(solar + wind, demand_mw, battery_mwh)

    total_demand = demand_mw.sum()
    unmet = dispatch["grid_import"].sum()
    served = total_demand - unmet
    exported = dispatch["grid_export"].sum()
    coverage = served / total_demand

    fin = system_financials(
        solar_mw, wind_mw, battery_mwh, solar.sum(), wind.sum(), avoided_cost,
        annual_served_mwh=served, annual_export_mwh=exported, assumptions=assumptions,
    )
    lcoe_val = fin["served_lcoe_usd_mwh"]
    if not np.isfinite(lcoe_val):
        lcoe_val = 1000.0
    penalty = penalty_weight * max(min_coverage - coverage, 0) * 1000
    return lcoe_val + penalty, coverage, fin


def optimize_mix(demand_mw_flat=12.0, avoided_cost=65, min_coverage=0.90,
                 starts=((15, 15, 30), (40, 20, 60), (60, 10, 100)),
                 bounds=BOUNDS, assumptions=None):
    resource_data = generate_site_data()
    demand_mw = np.full(8760, demand_mw_flat)

    def objective(x):
        return evaluate_configuration(x, resource_data, demand_mw, avoided_cost,
                                      min_coverage, assumptions=assumptions)[0]

    best = None
    for x0 in starts:
        res = minimize(objective, x0=x0, bounds=bounds, method="Nelder-Mead",
                       options={"xatol": 0.1, "fatol": 0.05, "maxiter": 400})
        if best is None or res.fun < best.fun:
            best = res

    _, coverage, fin = evaluate_configuration(best.x, resource_data, demand_mw,
                                              avoided_cost, min_coverage,
                                              assumptions=assumptions)
    on_bound = [name for name, v, (lo, hi) in zip(
        ["solar", "wind", "battery"], best.x, bounds)
        if abs(v - hi) < 0.5]

    return {
        "solar_mw": round(float(best.x[0]), 2),
        "wind_mw": round(float(best.x[1]), 2),
        "battery_mwh": round(float(best.x[2]), 2),
        "coverage_ratio": coverage,
        "blended_lcoe_usd_mwh": fin["blended_lcoe_usd_mwh"],
        "served_lcoe_usd_mwh": fin["served_lcoe_usd_mwh"],
        "npv_usd": fin["npv_usd"],
        "irr_pct": fin["irr_pct"],
        "irr_pretax_pct": fin["irr_pretax_pct"],
        "payback_yr": fin["payback_yr"],
        "capex_total_usd": fin["capex_total_usd"],
        "after_tax_cash_flows": fin["after_tax_cash_flows"],
        "variables_on_upper_bound": on_bound,
    }


if __name__ == "__main__":
    best = optimize_mix()
    for k, v in best.items():
        if k != "after_tax_cash_flows":
            print(f"{k}: {v}")
