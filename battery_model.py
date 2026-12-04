"""
battery_model.py
-----------------
Simple hourly battery dispatch simulation:
  - Charges from renewable surplus (generation > demand)
  - Discharges to cover renewable deficit (demand > generation)
  - Respects capacity (MWh), power rating (MW, via C-rate), round-trip
    efficiency, and state-of-charge (SOC) limits.

This is a rule-based ("greedy") dispatch, not a full optimization —
appropriate for a techno-economic screening study.
"""

import numpy as np


def simulate_battery(generation_mw, demand_mw, capacity_mwh, c_rate=0.5,
                      round_trip_eff=0.90, soc_min=0.10, soc_max=0.95,
                      soc_init=0.5):
    """
    Parameters
    ----------
    generation_mw  : array-like, hourly combined solar+wind output (MW)
    demand_mw      : array-like, hourly load/demand target (MW)
    capacity_mwh   : battery energy capacity (MWh)
    c_rate         : charge/discharge power limit as fraction of capacity per hour
    round_trip_eff : round-trip efficiency (applied on charge side)
    soc_min/soc_max: usable state-of-charge bounds (fraction of capacity)
    soc_init       : starting state of charge (fraction)

    Returns
    -------
    dict with hourly arrays: 'grid_export', 'grid_import', 'soc', 'curtailed'
    """
    gen = np.asarray(generation_mw, dtype=float)
    load = np.asarray(demand_mw, dtype=float)
    n = len(gen)

    if capacity_mwh <= 0:
        # No storage: direct match, surplus is curtailed/exported, deficit is import
        net = gen - load
        return {
            "grid_export": np.clip(net, 0, None),
            "grid_import": np.clip(-net, 0, None),
            "soc": np.zeros(n),
            "curtailed": np.zeros(n),
        }

    max_power = capacity_mwh * c_rate  # MW
    soc = np.zeros(n)
    soc_mwh = soc_init * capacity_mwh
    grid_export = np.zeros(n)
    grid_import = np.zeros(n)
    curtailed = np.zeros(n)

    for i in range(n):
        net = gen[i] - load[i]  # positive = surplus, negative = deficit

        if net > 0:
            # Try to charge battery first
            headroom_mwh = soc_max * capacity_mwh - soc_mwh
            charge_mw = min(net, max_power, headroom_mwh / round_trip_eff)
            soc_mwh += charge_mw * round_trip_eff
            remainder = net - charge_mw
            grid_export[i] = remainder  # excess beyond battery capacity -> export/curtail
        else:
            deficit = -net
            available_mwh = soc_mwh - soc_min * capacity_mwh
            discharge_mw = min(deficit, max_power, max(available_mwh, 0))
            soc_mwh -= discharge_mw
            grid_import[i] = deficit - discharge_mw  # unmet deficit -> import from grid

        soc[i] = soc_mwh / capacity_mwh

    return {
        "grid_export": grid_export,
        "grid_import": grid_import,
        "soc": soc,
        "curtailed": curtailed,
    }


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data_generator import generate_site_data
    from solar_model import solar_power_output
    from wind_model import wind_farm_output

    data = generate_site_data()
    solar = solar_power_output(data["ghi_w_m2"], data["temp_c"], capacity_mw=10)
    wind = wind_farm_output(data["wind_speed_ms"], capacity_mw=10)
    generation = solar + wind
    demand = np.full(len(generation), 12.0)  # flat 12 MW demand assumption

    result = simulate_battery(generation, demand, capacity_mwh=20)
    print(f"Total grid import (unmet demand): {result['grid_import'].sum():,.0f} MWh")
    print(f"Total grid export (curtailed surplus): {result['grid_export'].sum():,.0f} MWh")
    print(f"Average SOC: {result['soc'].mean():.1%}")
