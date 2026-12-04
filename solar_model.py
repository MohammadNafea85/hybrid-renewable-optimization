"""
solar_model.py
--------------
Converts GHI + ambient temperature into AC power output for a fixed-tilt
utility-scale PV plant, using a simplified but industry-standard approach:

    P_dc = capacity_MW * (GHI / 1000) * derate_temp
    P_ac = P_dc * inverter_efficiency * system_losses

Temperature derating uses the standard PV temperature coefficient
(~ -0.40%/°C above 25°C cell temperature), with cell temp estimated via
the NOCT (Nominal Operating Cell Temperature) approximation.
"""

import numpy as np


def cell_temperature(ghi, temp_ambient, noct=45):
    """Estimate PV cell temperature from ambient temp + irradiance (NOCT model)."""
    return temp_ambient + (noct - 20) / 800 * ghi


def solar_power_output(ghi_series, temp_series, capacity_mw,
                        temp_coeff=-0.004, inverter_eff=0.97,
                        system_losses=0.92):
    """
    Parameters
    ----------
    ghi_series   : array-like, W/m2, hourly
    temp_series  : array-like, deg C, hourly ambient temperature
    capacity_mw  : installed DC capacity in MW
    temp_coeff   : power temperature coefficient (fraction per °C, negative)
    inverter_eff : DC->AC inverter efficiency
    system_losses: combined losses (soiling, wiring, mismatch, availability)

    Returns
    -------
    np.ndarray of AC power output in MW, same length as input series
    """
    ghi = np.asarray(ghi_series, dtype=float)
    temp = np.asarray(temp_series, dtype=float)

    t_cell = cell_temperature(ghi, temp)
    derate = 1 + temp_coeff * (t_cell - 25)
    derate = np.clip(derate, 0.5, 1.05)  # sanity bound

    p_dc = capacity_mw * (ghi / 1000) * derate
    p_ac = p_dc * inverter_eff * system_losses
    return np.clip(p_ac, 0, capacity_mw)  # AC output cannot exceed nameplate


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pandas as pd
    from data_generator import generate_site_data

    data = generate_site_data()
    power = solar_power_output(data["ghi_w_m2"], data["temp_c"], capacity_mw=10)
    annual_mwh = power.sum()
    capacity_factor = annual_mwh / (10 * 8760)
    print(f"10 MW Solar plant -> Annual energy: {annual_mwh:,.0f} MWh")
    print(f"Capacity factor: {capacity_factor:.1%}")
