"""Tests for the daily job and the live store (DEP-02), with fake forecast data."""

from datetime import date, timedelta

import pandas as pd
import pytest

from pipeline.daily_job import run
from pipeline.store import read_predictions
from src.data.synthetic import synthetic_daily
from src.serving import DataUnavailable, DummyPersistenceModel


def make_fetch(run_date: date, tmax_overrides=None, incomplete_as_of=False):
    def fake_fetch(city, past_days, forecast_days):
        df = synthetic_daily(run_date - timedelta(days=past_days), run_date + timedelta(days=forecast_days - 1))
        df["source"] = "forecast"
        for d, t in (tmax_overrides or {}).items():
            df.loc[df["date"] == pd.Timestamp(d), "tmax"] = t
        if incomplete_as_of:
            df.loc[df["date"] == pd.Timestamp(run_date - timedelta(days=1)), "n_hours"] = 20
        return df

    return fake_fetch


MODEL = DummyPersistenceModel(alert_threshold_c=35.0)


def test_run_stores_prediction_and_openmeteo_forecast(tmp_path):
    store = tmp_path / "p.sqlite"
    d = date(2026, 7, 10)
    s = run("tunis", store, d, make_fetch(d, {"2026-07-09": 36.0, "2026-07-10": 34.2}), MODEL)
    df = read_predictions(store)
    assert len(df) == 1
    r = df.iloc[0]
    assert r["target_date"] == pd.Timestamp("2026-07-10") and r["as_of_date"] == pd.Timestamp("2026-07-09")
    assert r["pred_tmax_c"] == 36.0 and r["pred_alert"] == 1  # persistence of a hot day
    assert r["openmeteo_forecast_tmax_c"] == 34.2
    assert "dummy" in r["model_version"]
    assert pd.isna(r["observed_tmax_c"])  # target day not over yet
    assert s["observed_rows_updated"] == 0


def test_rerun_same_day_is_idempotent(tmp_path):
    store = tmp_path / "p.sqlite"
    d = date(2026, 7, 10)
    run("tunis", store, d, make_fetch(d), MODEL)
    run("tunis", store, d, make_fetch(d), MODEL)
    assert len(read_predictions(store)) == 1


def test_next_run_fills_yesterdays_observed(tmp_path):
    store = tmp_path / "p.sqlite"
    d1, d2 = date(2026, 7, 10), date(2026, 7, 11)
    run("tunis", store, d1, make_fetch(d1), MODEL)
    s = run("tunis", store, d2, make_fetch(d2, {"2026-07-10": 37.5}), MODEL)
    df = read_predictions(store).set_index("target_date")
    assert len(df) == 2
    assert df.loc["2026-07-10", "observed_tmax_c"] == 37.5
    assert df.loc["2026-07-10", "observed_alert"] == 1
    assert pd.isna(df.loc["2026-07-11", "observed_tmax_c"])
    assert s["observed_rows_updated"] == 1


def test_incomplete_input_day_fails_loudly(tmp_path):
    d = date(2026, 7, 10)
    with pytest.raises(DataUnavailable):
        run("tunis", tmp_path / "p.sqlite", d, make_fetch(d, incomplete_as_of=True), MODEL)
