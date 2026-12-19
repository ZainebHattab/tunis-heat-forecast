"""Synthetic Tunis-like data for tests and offline dry runs. NOT real weather data.

It mimics the daily schema and the rough climate of Tunis (annual cycle of Tmax from about
16 °C in January to about 33 °C in August, autocorrelated anomalies, occasional heat waves)
so that code can be run end to end without network access. Never report numbers computed
on it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.fetch import DAILY_COLUMNS, HOURLY_VARS


def synthetic_daily(start="2017-01-01", end="2025-12-31", city="tunis", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    doy = dates.dayofyear.to_numpy()
    clim = 24.5 - 8.5 * np.cos(2 * np.pi * (doy - 20) / 365.25)
    # AR(1) anomaly + a few heat-wave bumps in summer
    anom = np.zeros(n)
    eps = rng.normal(0, 1.8, n)
    for i in range(1, n):
        anom[i] = 0.7 * anom[i - 1] + eps[i]
    summer = np.where((doy > 160) & (doy < 250))[0]
    n_waves = min(len(summer), max(1, n // 365) * 2)
    for start_i in rng.choice(summer, size=n_waves, replace=False) if n_waves else []:
        length = rng.integers(3, 8)
        anom[start_i : start_i + length] += rng.uniform(5, 9)
    trend = 0.04 * (dates.year.to_numpy() - 2017)
    tmax = clim + anom + trend
    tmin = tmax - rng.uniform(7, 11, n)
    df = pd.DataFrame(
        {
            "date": dates,
            "city": city,
            "tmax": tmax.round(1),
            "tmin": tmin.round(1),
            "tmean": ((tmax + tmin) / 2).round(1),
            "humidity_mean": np.clip(70 - 0.8 * anom + rng.normal(0, 6, n), 15, 100).round(1),
            "wind_max": np.clip(rng.gamma(4, 5, n), 2, 90).round(1),
            "pressure_mean": (1012 - 0.4 * anom + rng.normal(0, 4, n)).round(1),
            "cloud_mean": np.clip(rng.normal(35, 25, n), 0, 100).round(1),
            "precip_sum": np.where(rng.random(n) < 0.15, rng.gamma(1.2, 4, n), 0).round(1),
            "n_hours": 24,
            "source": "archive",
        }
    )
    return df[DAILY_COLUMNS]


def synthetic_payload(start="2024-07-01", days=3, seed=0, missing_last_hours=0) -> dict:
    """An Open-Meteo-like JSON payload with hourly values (for mocked API tests)."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=24 * days, freq="h")
    hour = times.hour.to_numpy()
    temp = 26 + 6 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.5, len(times))
    hourly = {
        "time": times.strftime("%Y-%m-%dT%H:%M").tolist(),
        "temperature_2m": temp.round(1).tolist(),
        "relative_humidity_2m": rng.uniform(40, 80, len(times)).round(0).tolist(),
        "wind_speed_10m": rng.uniform(5, 30, len(times)).round(1).tolist(),
        "surface_pressure": rng.uniform(1005, 1015, len(times)).round(1).tolist(),
        "cloud_cover": rng.uniform(0, 100, len(times)).round(0).tolist(),
        "precipitation": [0.0] * len(times),
    }
    if missing_last_hours:
        for var in HOURLY_VARS:
            hourly[var][-missing_last_hours:] = [None] * missing_last_hours
    return {
        "latitude": 36.8,
        "longitude": 10.2,
        "timezone": "Africa/Tunis",
        "hourly_units": {
            "time": "iso8601",
            "temperature_2m": "°C",
            "relative_humidity_2m": "%",
            "wind_speed_10m": "km/h",
            "surface_pressure": "hPa",
            "cloud_cover": "%",
            "precipitation": "mm",
        },
        "hourly": hourly,
    }
