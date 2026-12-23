"""Tests for the Target B baselines (MD-03)."""

import numpy as np
import pandas as pd

from src.baselines_b import _doy, alert_climatology, evaluate_baselines, summary_table
from src.data.synthetic import synthetic_daily
from src.threshold import provisional_splits


def test_doy_merges_feb_29():
    d = pd.Series(pd.to_datetime(["2024-02-28", "2024-02-29", "2024-03-01", "2023-03-01", "2024-12-31"]))
    assert _doy(d).tolist() == [59, 59, 60, 60, 365]


def test_alert_climatology_is_a_frequency_and_peaks_in_summer():
    df = synthetic_daily("2017-01-01", "2022-12-31")
    freq = alert_climatology(df, threshold=float(df["tmax"].quantile(0.95)))
    assert len(freq) == 366 and np.isnan(freq[0])
    assert np.nanmin(freq) >= 0 and np.nanmax(freq) <= 1
    assert np.nanargmax(freq) in range(150, 260)
    assert freq[15] == 0  # mid-January


def test_evaluate_baselines_shapes_and_ranges():
    df = synthetic_daily("2017-01-01", "2023-12-31")
    res = evaluate_baselines(df, provisional_splits(df))
    assert len(res) == 6 and set(res["model"]) == {"persistence", "climatology"}
    for col in ["precision", "recall", "f1", "pr_auc"]:
        assert res[col].between(0, 1).all()
    # on autocorrelated data, persistence must beat the no-skill PR-AUC
    pers = res[res["model"] == "persistence"]
    assert (pers["pr_auc"] > pers["positive_rate"]).all()
    s = summary_table(res)
    assert list(s.index) == ["persistence", "climatology"]
