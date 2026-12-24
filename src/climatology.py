"""Day-of-year climatology of Tmax (DP-01).

Target A is modeled as an anomaly: Tmax_hat = clim(target day) + anomaly_hat.

Fit on the training rows of a fold only. The calendar has 365 days and 29 February shares
the slot of 28 February (same convention as src/baselines_b.py). Each day's value is the
mean of all training values within +/- ``half_window`` days, wrapping around the new year.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HALF_WINDOW_DAYS = 15
N_DAYS = 365


def day_of_year_365(dates) -> np.ndarray:
    """Day of year in 1..365; 29 February maps to the same day as 28 February."""
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    doy = d.dayofyear.to_numpy()
    return doy - (d.is_leap_year & (doy >= 60)).astype(int)


@dataclass(frozen=True)
class Climatology:
    """Fitted climatology: ``values[i]`` is the normal Tmax (°C) of day of year ``i + 1``."""

    values: np.ndarray

    def predict(self, dates) -> np.ndarray:
        """Normal Tmax for each date. For a forecast, pass the target dates (d+1)."""
        return self.values[day_of_year_365(dates) - 1]


def fit_climatology(
    train_df: pd.DataFrame, half_window: int = HALF_WINDOW_DAYS, column: str = "tmax"
) -> Climatology:
    """Fit on the training rows only. Missing values are ignored."""
    if not 0 <= half_window <= N_DAYS // 2:
        raise ValueError(f"half_window must be between 0 and {N_DAYS // 2}, got {half_window}")
    rows = train_df[["date", column]].dropna()
    idx = day_of_year_365(rows["date"]) - 1
    sums = np.bincount(idx, weights=rows[column].to_numpy(dtype=float), minlength=N_DAYS)
    counts = np.bincount(idx, minlength=N_DAYS)

    # circular window: pool sums and counts, so days with more samples weigh more
    shifts = range(-half_window, half_window + 1)
    window_sums = sum(np.roll(sums, s) for s in shifts)
    window_counts = sum(np.roll(counts, s) for s in shifts)
    if (window_counts == 0).any():
        raise ValueError("Not enough training data: some days of the year have no values")
    return Climatology(window_sums / window_counts)
