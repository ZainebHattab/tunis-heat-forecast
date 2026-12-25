"""DP-06: independent tests of Zaineb's features, climatology and splits, plus the threshold.

Written by Chaima as the second pair of eyes (rule: each of us tests the other's code).
Each test targets one leakage or alignment risk from the leakage checklist.
"""

import numpy as np
import pandas as pd
import pytest

from src.climatology import day_of_year_365, fit_climatology
from src.data.synthetic import synthetic_daily
from src.features import ANOMALY_COLUMN, FEATURE_COLUMNS, make_features
from src.splits import walk_forward_splits
from src.threshold import compute_threshold, threshold_report


@pytest.fixture(scope="module")
def daily():
    return synthetic_daily("2017-01-01", "2026-06-30", seed=3)


# ---------------------------------------------------------------- features: alignment
def test_lags_point_to_the_right_calendar_days(daily):
    X = make_features(daily)
    by_date = daily.set_index("date")["tmax"]
    d = pd.Timestamp("2024-07-15")
    row = X[daily["date"] == d].iloc[0]
    assert row["tmax_lag1"] == by_date[d]
    assert row["tmax_lag2"] == by_date[d - pd.Timedelta(days=1)]
    assert row["tmax_lag3"] == by_date[d - pd.Timedelta(days=2)]
    assert row["tmax_lag7"] == by_date[d - pd.Timedelta(days=6)]


def test_rolling_windows_end_on_day_d(daily):
    X = make_features(daily)
    i = daily.index[daily["date"] == pd.Timestamp("2023-03-10")][0]
    assert X.loc[i, "tmax_roll3"] == pytest.approx(daily.loc[i - 2 : i, "tmax"].mean())
    assert X.loc[i, "tmax_roll7"] == pytest.approx(daily.loc[i - 6 : i, "tmax"].mean())


def test_no_future_value_changes_any_past_feature(daily):
    cut = pd.Timestamp("2022-08-01")
    X = make_features(daily)
    poisoned = daily.copy()
    after = poisoned["date"] > cut
    for col in ["tmax", "tmin", "tmean", "humidity_mean", "wind_max", "pressure_mean", "cloud_mean", "precip_sum"]:
        poisoned.loc[after, col] = 999.0
    Xp = make_features(poisoned)
    upto = (daily["date"] <= cut).to_numpy()
    pd.testing.assert_frame_equal(X[upto], Xp[upto])


def test_features_do_not_depend_on_rows_after_the_end_of_the_input(daily):
    """Training on a fold must give the same features as the full table for those rows."""
    full = make_features(daily)
    part = daily[daily["date"] <= "2021-12-31"]
    pd.testing.assert_frame_equal(make_features(part), full.loc[part.index])


def test_doy_encodes_the_target_day_and_stays_in_range(daily):
    X = make_features(daily)
    assert X[["doy_sin", "doy_cos"]].abs().max().max() <= 1 + 1e-12
    r = np.hypot(X["doy_sin"], X["doy_cos"])
    assert np.allclose(r, 1)
    i = daily.index[daily["date"] == pd.Timestamp("2023-12-31")][0]  # target = 1 January
    assert X.loc[i, "doy_sin"] == pytest.approx(np.sin(2 * np.pi * 1 / 365.25))


def test_feature_columns_are_stable(daily):
    assert list(make_features(daily).columns) == FEATURE_COLUMNS
    clim = fit_climatology(daily[daily["date"] < "2023-01-01"])
    assert list(make_features(daily, clim).columns) == [*FEATURE_COLUMNS, ANOMALY_COLUMN]


# ---------------------------------------------------------------- climatology
def test_climatology_ignores_rows_outside_training(daily):
    train = daily[daily["date"] < "2023-01-01"]
    a = fit_climatology(train)
    b = fit_climatology(pd.concat([train, daily[daily["date"] >= "2023-01-01"].assign(tmax=80.0)])
                        [lambda d: d["date"] < "2023-01-01"])
    assert np.array_equal(a.values, b.values)


def test_climatology_has_a_summer_peak_and_365_values(daily):
    clim = fit_climatology(daily[daily["date"] < "2023-01-01"])
    assert clim.values.shape == (365,)
    peak = int(np.argmax(clim.values)) + 1
    assert 170 <= peak <= 240  # between mid-June and end of August


def test_feb_29_and_dec_31_map_inside_the_calendar():
    doy = day_of_year_365(["2024-02-28", "2024-02-29", "2024-03-01", "2024-12-31", "2023-12-31"])
    assert doy.tolist() == [59, 59, 60, 365, 365]


# ---------------------------------------------------------------- splits
def test_splits_are_ordered_expanding_and_disjoint(daily):
    folds = list(walk_forward_splits(daily))
    assert len(folds) == 3
    dates = daily["date"]
    prev_train = 0
    for tr, te in folds:
        assert len(set(tr) & set(te)) == 0
        assert dates.iloc[tr].max() < dates.iloc[te].min()  # never shuffled, train before test
        assert len(tr) > prev_train  # expanding window
        prev_train = len(tr)
        assert dates.iloc[te].dt.year.nunique() == 1  # one calendar year per test block
    assert [dates.iloc[te].dt.year.iloc[0] for _, te in folds] == [2023, 2024, 2025]


def test_the_final_check_year_is_never_used(daily):
    used = np.concatenate([np.concatenate([tr, te]) for tr, te in walk_forward_splits(daily)])
    assert daily["date"].iloc[used].dt.year.max() == 2025


def test_splits_fail_loudly_without_data():
    short = synthetic_daily("2024-01-01", "2024-12-31")
    with pytest.raises(ValueError):
        list(walk_forward_splits(short))


# ---------------------------------------------------------------- threshold with the real splits
def test_threshold_per_fold_uses_training_rows_only(daily):
    folds = list(walk_forward_splits(daily))
    rep = threshold_report(daily, folds)
    for (tr, _), thr in zip(folds, rep["threshold_c"]):
        assert thr == pytest.approx(round(compute_threshold(daily.iloc[tr]), 2))
    hot = daily.copy()
    _, te = folds[-1]
    hot.loc[hot.index[te], "tmax"] += 20
    assert threshold_report(hot, folds)["threshold_c"].iloc[-1] == rep["threshold_c"].iloc[-1]
