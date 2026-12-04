"""
data_generator.py
------------------
Generates one full year (8760 hours) of synthetic solar irradiance (GHI),
wind speed, and ambient temperature data for a representative site:
Zafarana, Red Sea Coast, Egypt (Lat 29.1 N, Lon 32.65 E) — one of Egypt's
premier wind & solar resource zones.

WHY SYNTHETIC DATA?
This sandbox has no internet access. In a real deployment, replace the
`generate_site_data()` function body with a call to the NASA POWER API:

    https://power.larc.nasa.gov/api/temporal/hourly/point
    ?parameters=ALLSKY_SFC_SW_DWN,WS10M,T2M
    &community=RE&longitude=32.65&latitude=29.1
    &start=20230101&end=20231231&format=CSV

The synthetic profiles below are calibrated to match published annual
averages for this site:
  - GHI:        ~2,150 kWh/m2/year (typical Red Sea coast)
  - Wind speed: ~8.5 m/s average at 80m hub height (Zafarana wind corridor)
  - Temperature: Mediterranean-desert seasonal pattern
"""

import numpy as np
import pandas as pd


def generate_site_data(year=2025, seed=42):
    """
    Build an hourly synthetic dataset for one full year.

    Returns
    -------
    pd.DataFrame indexed by hourly timestamp with columns:
        ghi_w_m2      : Global Horizontal Irradiance (W/m2)
        wind_speed_ms : Wind speed at hub height (m/s)
        temp_c        : Ambient temperature (deg C)
    """
    rng = np.random.default_rng(seed)

    timestamps = pd.date_range(f"{year}-01-01", periods=8760, freq="h")
    hour_of_day = timestamps.hour + timestamps.minute / 60
    day_of_year = timestamps.dayofyear

    # ---------- SOLAR: diurnal cosine arc modulated by seasonal amplitude ----------
    # Seasonal factor: peak in June (day~172), trough in December
    seasonal_solar = 0.75 + 0.25 * np.cos(2 * np.pi * (day_of_year - 172) / 365)
    # Diurnal arc: zero before sunrise (6:00) and after sunset (18:00), peak at noon
    solar_arc = np.clip(np.sin(np.pi * (hour_of_day - 6) / 12), 0, None)
    ghi_clear_sky = 1030 * solar_arc * seasonal_solar  # W/m2 peak ~1030 in summer noon

    # Cloud/atmospheric noise (Red Sea coast is mostly clear -> low noise)
    cloud_factor = np.clip(rng.normal(1.0, 0.06, size=8760), 0.6, 1.05)
    ghi = np.clip(ghi_clear_sky * cloud_factor, 0, None)

    # ---------- WIND: Weibull-distributed speed with diurnal + seasonal pattern ----------
    # Zafarana has a strong nocturnal/pressure-gradient wind regime (afternoon-evening peak)
    seasonal_wind = 1.0 + 0.15 * np.cos(2 * np.pi * (day_of_year - 60) / 365)  # spring peak
    diurnal_wind = 1.0 + 0.20 * np.sin(2 * np.pi * (hour_of_day - 14) / 24)
    weibull_base = rng.weibull(2.2, size=8760) * 9.6  # shape k=2.2, scale ~9.6 -> mean ~8.5
    wind_speed = weibull_base * seasonal_wind * diurnal_wind
    wind_speed = np.clip(wind_speed, 0, 30)

    # ---------- TEMPERATURE: seasonal + diurnal swing ----------
    seasonal_temp = 22 + 8 * np.cos(2 * np.pi * (day_of_year - 200) / 365)
    diurnal_temp = 6 * np.sin(2 * np.pi * (hour_of_day - 15) / 24)
    temp_noise = rng.normal(0, 1.2, size=8760)
    temp_c = seasonal_temp + diurnal_temp + temp_noise

    df = pd.DataFrame(
        {
            "ghi_w_m2": ghi,
            "wind_speed_ms": wind_speed,
            "temp_c": temp_c,
        },
        index=timestamps,
    )

    return df


if __name__ == "__main__":
    import os
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..", "data", "site_resource_data.csv")
    data = generate_site_data()
    data.to_csv(save_path)
    print("Annual GHI total: {:.0f} kWh/m2/year".format(data["ghi_w_m2"].sum() / 1000))
    print("Average wind speed: {:.2f} m/s".format(data["wind_speed_ms"].mean()))
    print(f"Data saved to {save_path}")
