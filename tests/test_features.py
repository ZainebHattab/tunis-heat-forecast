"""Tests for src/features.py (DP-02)."""

import numpy as np
import pandas as pd
import pytest

from src.climatology import fit_climatology
from src.data.synthetic import synthetic_daily
from src.features import ANOMALY_COLUMN, FEATURE_COLUMNS, make_features


def test_columns_and_index():
    df = synthetic_daily("2024-01-01", "2024-03-31")
    df.index = df.index + 100
    X = make_features(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert X.index.equals(df.index)


def test_no_future_rows_are_used():
    df = synthetic_daily("2023-01-01", "2024-03-31")
    clim = fit_climatology(df[df["date"].dt.year == 2023])
    changed = df.copy()
    numeric = ["tmax", "tmin", "tmean", "humidity_mean", "wind_max",
               "pressure_mean", "cloud_mean", "precip_sum"]
    changed.loc[401:, numeric] = 99.0
    pd.testing.assert_frame_equal(
        make_features(changed, clim).loc[:400], make_features(df, clim).loc[:400]
    )


def test_short_history_gives_the_same_last_row():
    """The API builds features from about 30 days: same values as in training."""
    df = synthetic_daily("2023-01-01", "2024-03-31")
    clim = fit_climatology(df[df["date"].dt.year == 2023])
    pd.testing.assert_series_equal(
        make_features(df.tail(30), clim).iloc[-1], make_features(df, clim).iloc[-1]
    )


def test_anomaly_is_tmax_minus_normal_of_day_d():
    df = synthetic_daily("2023-01-01", "2024-03-31")
    clim = fit_climatology(df)
    X = make_features(df, clim)
    np.testing.assert_allclose(X[ANOMALY_COLUMN], df["tmax"] - clim.predict(df["date"]))


def test_missing_day_gives_nan_not_a_shifted_value():
    df = synthetic_daily("2024-01-01", "2024-01-20").drop(index=10).reset_index(drop=True)
    X = make_features(df)
    assert np.isnan(X.loc[10, "tmax_lag2"])
    assert X.loc[11, "tmax_lag2"] == pytest.approx(df.loc[10, "tmax"])
