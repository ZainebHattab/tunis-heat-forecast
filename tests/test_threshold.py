"""Tests for src/threshold.py (DP-05). Zaineb: add your independent checks in DP-06."""

import numpy as np
import pandas as pd
import pytest

from src.data.synthetic import synthetic_daily
from src.threshold import compute_threshold, make_target_b, provisional_splits, threshold_report


def test_threshold_is_training_quantile():
    df = pd.DataFrame({"tmax": np.arange(1, 101, dtype=float)})
    assert compute_threshold(df, 0.95) == pytest.approx(np.quantile(np.arange(1, 101), 0.95))


def test_threshold_ignores_missing_and_rejects_empty():
    df = pd.DataFrame({"tmax": [20.0, None, 30.0]})
    assert compute_threshold(df, 0.9) == pytest.approx(np.quantile([20, 30], 0.9))
    with pytest.raises(ValueError):
        compute_threshold(pd.DataFrame({"tmax": [None, None]}))


def test_threshold_uses_training_rows_only():
    df = synthetic_daily("2017-01-01", "2022-12-31")
    (tr, te), *_ = list(provisional_splits(df, n_test_years=1))
    before = threshold_report(df, [(tr, te)])["threshold_c"].iloc[0]
    df.loc[te, "tmax"] = 60.0  # make the test year absurdly hot
    after = threshold_report(df, [(tr, te)])["threshold_c"].iloc[0]
    assert before == after


def test_target_b_is_next_day_and_matches_by_date():
    df = pd.DataFrame(
        {"date": pd.to_datetime(["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-05"]),
         "tmax": [30.0, 40.0, 31.0, 41.0]}
    )
    y = make_target_b(df, threshold=35.0)
    # 07-01 -> 07-02 hot; 07-02 -> 07-03 not; 07-03 -> 07-04 missing; 07-05 -> unknown
    assert y.iloc[0] == 1.0 and y.iloc[1] == 0.0
    assert np.isnan(y.iloc[2]) and np.isnan(y.iloc[3])


def test_threshold_report_columns_and_alert_rate():
    df = synthetic_daily("2017-01-01", "2023-12-31")
    rep = threshold_report(df, provisional_splits(df))
    assert len(rep) == 3
    assert (rep["train_end"] < rep["test_start"]).all()
    assert rep["alert_days_train"].div(rep["train_rows"]).between(0.04, 0.06).all()
    assert set(["threshold_c", "alert_days_test", "enough_alert_days"]) <= set(rep.columns)


def test_boolean_masks_are_accepted():
    df = synthetic_daily("2017-01-01", "2020-12-31")
    years = df["date"].dt.year
    rep = threshold_report(df, [((years < 2020).to_numpy(), (years == 2020).to_numpy())])
    assert rep["test_rows"].iloc[0] == 366
