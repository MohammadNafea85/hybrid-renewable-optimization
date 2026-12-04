"""
wind_model.py
-------------
Models a generic 2.5 MW utility-scale wind turbine (similar class to
GE 2.5-120 / Vestas V100-2.0) using a standard piecewise power curve:

    - Below cut-in (3 m/s):        0 output
    - Cut-in to rated (3-12 m/s):  cubic ramp-up (P ~ v^3, air-density physics)
    - Rated to cut-out (12-25 m/s): flat at rated power
    - Above cut-out (25 m/s):      0 output (safety shutdown)

Wind farm output = single-turbine curve x number of turbines x wake/array
efficiency losses.
"""

import numpy as np


TURBINE_RATED_MW = 2.5
CUT_IN, RATED_SPEED, CUT_OUT = 3.0, 12.0, 25.0


def single_turbine_power(wind_speed):
    """
    Power output (MW) of one 2.5 MW turbine given wind speed (m/s),
    vectorized over an array.
    """
    v = np.asarray(wind_speed, dtype=float)
    power = np.zeros_like(v)

    # Cubic ramp-up region between cut-in and rated speed
    ramp_mask = (v >= CUT_IN) & (v < RATED_SPEED)
    power[ramp_mask] = TURBINE_RATED_MW * (
        (v[ramp_mask] - CUT_IN) / (RATED_SPEED - CUT_IN)
    ) ** 3

    # Rated (flat) region
    flat_mask = (v >= RATED_SPEED) & (v <= CUT_OUT)
    power[flat_mask] = TURBINE_RATED_MW

    # Above cut-out -> safety shutdown -> 0 (already zero by init)
    return power


def wind_farm_output(wind_speed_series, capacity_mw, wake_loss=0.08,
                      availability=0.97):
    """
    Parameters
    ----------
    wind_speed_series : array-like, m/s, hourly hub-height wind speed
    capacity_mw       : desired total installed wind capacity (MW)
    wake_loss         : energy loss from turbine wake interaction (array effect)
    availability      : technical availability factor (O&M downtime)

    Returns
    -------
    np.ndarray of farm AC power output in MW
    """
    n_turbines = capacity_mw / TURBINE_RATED_MW
    per_turbine = single_turbine_power(wind_speed_series)
    farm_power = per_turbine * n_turbines * (1 - wake_loss) * availability
    return np.clip(farm_power, 0, capacity_mw)


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data_generator import generate_site_data

    data = generate_site_data()
    power = wind_farm_output(data["wind_speed_ms"], capacity_mw=10)
    annual_mwh = power.sum()
    capacity_factor = annual_mwh / (10 * 8760)
    print(f"10 MW Wind farm -> Annual energy: {annual_mwh:,.0f} MWh")
    print(f"Capacity factor: {capacity_factor:.1%}")
