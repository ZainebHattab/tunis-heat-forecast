"""PROVISIONAL features, used only until Zaineb's src/features.py (DP-02) is merged.

Rule 3 of the project says features.py is the single source of features. This file exists so
Target B modelling (MD-07 to MD-11) can be written and tested before DP-02 lands. It follows
the DP-02 task description (lags 1/2/3/7, rolling means, humidity, wind, pressure, cloud,
day-of-year sin/cos) so the switch should change little.

TO DELETE when DP-02 is merged: ``get_feature_builder()`` in src/train_b.py then picks up
``src.features.make_features`` and ``FEATURE_COLUMNS`` automatically.

Convention: the row of day d (the last observed day) predicts day d+1. "lag 1" is day d.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "tmax_lag1",
    "tmax_lag2",
    "tmax_lag3",
    "tmax_lag7",
    "tmax_roll3",
    "tmax_roll7",
    "tmin_lag1",
    "tmean_lag1",
    "humidity_lag1",
    "wind_max_lag1",
    "pressure_lag1",
    "pressure_change1",
    "cloud_lag1",
    "precip_lag1",
    "doy_sin",
    "doy_cos",
]


def make_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Feature table with the same index as ``daily_df`` (one row per observed day d).

    Lags are taken by calendar date, so a missing day gives NaN rather than a shifted value.
    Rolling means use days d-k+1..d only (no future rows) and need all k days.
    """
    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    by_date = df.set_index("date")
    full = by_date.reindex(pd.date_range(by_date.index.min(), by_date.index.max(), freq="D"))

    t = full["tmax"]
    feats = pd.DataFrame(index=full.index)
    for k in (1, 2, 3, 7):
        feats[f"tmax_lag{k}"] = t.shift(k - 1)
    feats["tmax_roll3"] = t.rolling(3, min_periods=3).mean()
    feats["tmax_roll7"] = t.rolling(7, min_periods=7).mean()
    feats["tmin_lag1"] = full["tmin"]
    feats["tmean_lag1"] = full["tmean"]
    feats["humidity_lag1"] = full["humidity_mean"]
    feats["wind_max_lag1"] = full["wind_max"]
    feats["pressure_lag1"] = full["pressure_mean"]
    feats["pressure_change1"] = full["pressure_mean"] - full["pressure_mean"].shift(1)
    feats["cloud_lag1"] = full["cloud_mean"]
    feats["precip_lag1"] = full["precip_sum"]
    target_doy = (full.index + pd.Timedelta(days=1)).dayofyear.to_numpy()
    feats["doy_sin"] = np.sin(2 * np.pi * target_doy / 365.25)
    feats["doy_cos"] = np.cos(2 * np.pi * target_doy / 365.25)

    out = feats.reindex(df["date"]).reset_index(drop=True)
    out.index = daily_df.index
    return out[FEATURE_COLUMNS]
