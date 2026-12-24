"""Tests for src/climatology.py (DP-01)."""

import numpy as np
import pandas as pd
import pytest

from src.baselines_b import _doy
from src.climatology import day_of_year_365, fit_climatology
from src.data.synthetic import synthetic_daily


def frame(start, end, tmax=20.0):
    return pd.DataFrame({"date": pd.date_range(start, end), "tmax": tmax})


def test_feb_29_shares_the_slot_of_feb_28():
    dates = ["2024-02-28", "2024-02-29", "2024-03-01", "2023-03-01", "2024-12-31"]
    assert day_of_year_365(dates).tolist() == [59, 59, 60, 60, 365]


def test_same_calendar_as_target_b():
    dates = pd.Series(pd.date_range("2019-01-01", "2028-12-31"))
    np.testing.assert_array_equal(day_of_year_365(dates), _doy(dates))


def test_constant_series_gives_constant_climatology():
    clim = fit_climatology(frame("2019-01-01", "2020-12-31"))
    assert len(clim.values) == 365
    np.testing.assert_allclose(clim.values, 20.0)


def test_window_wraps_around_new_year():
    df = frame("2021-01-01", "2021-12-31", tmax=0.0)
    df.loc[df["date"] == "2021-12-31", "tmax"] = 3.0
    clim = fit_climatology(df, half_window=1)
    assert clim.predict(["2022-01-01"])[0] == pytest.approx(1.0)
    assert clim.predict(["2022-01-02"])[0] == 0.0


def test_only_training_rows_matter():
    df = synthetic_daily("2017-01-01", "2023-12-31")
    train = df["date"].dt.year < 2023
    before = fit_climatology(df[train]).values
    df.loc[~train, "tmax"] = 99.0
    np.testing.assert_array_equal(fit_climatology(df[train]).values, before)


def test_missing_values_are_ignored():
    df = frame("2021-01-01", "2021-12-31")
    df.loc[100, "tmax"] = np.nan
    np.testing.assert_allclose(fit_climatology(df).values, 20.0)


def test_too_little_data_is_rejected():
    with pytest.raises(ValueError):
        fit_climatology(frame("2021-06-01", "2021-06-30"))
