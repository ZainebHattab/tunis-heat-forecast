"""The single source of features for training, the API and the daily job (DP-02).

The row of day d (the last observed day) predicts day d+1, so ``lag1`` is day d itself.
Lags and rolling windows are taken by calendar date and never use days after d.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.climatology import Climatology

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

# Added only when a fitted climatology is passed: Tmax of day d minus the normal of day d
ANOMALY_COLUMN = "tmax_anom_lag1"


def make_features(daily_df: pd.DataFrame, climatology: Climatology | None = None) -> pd.DataFrame:
    """One row of features per row of ``daily_df``, with the same index.

    ``climatology`` must be fitted on training rows only. A missing day gives NaN in the
    features that need it.
    """
    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    by_date = df.set_index("date")
    full = by_date.reindex(pd.date_range(by_date.index.min(), by_date.index.max(), freq="D"))

    tmax = full["tmax"]
    feats = pd.DataFrame(index=full.index)
    for k in (1, 2, 3, 7):
        feats[f"tmax_lag{k}"] = tmax.shift(k - 1)
    for k in (3, 7):
        feats[f"tmax_roll{k}"] = tmax.rolling(k, min_periods=k).mean()
    feats["tmin_lag1"] = full["tmin"]
    feats["tmean_lag1"] = full["tmean"]
    feats["humidity_lag1"] = full["humidity_mean"]
    feats["wind_max_lag1"] = full["wind_max"]
    feats["pressure_lag1"] = full["pressure_mean"]
    feats["pressure_change1"] = full["pressure_mean"].diff()
    feats["cloud_lag1"] = full["cloud_mean"]
    feats["precip_lag1"] = full["precip_sum"]
    target_doy = (full.index + pd.Timedelta(days=1)).dayofyear.to_numpy()
    feats["doy_sin"] = np.sin(2 * np.pi * target_doy / 365.25)
    feats["doy_cos"] = np.cos(2 * np.pi * target_doy / 365.25)

    columns = list(FEATURE_COLUMNS)
    if climatology is not None:
        feats[ANOMALY_COLUMN] = tmax - climatology.predict(full.index)
        columns.append(ANOMALY_COLUMN)

    out = feats.reindex(df["date"])[columns]
    out.index = daily_df.index
    return out
