"""EV-05: the reproduction and leakage checks work, and catch a planted leak."""

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import src.train_a as train_a
from src.data.synthetic import synthetic_daily
from src.reproduce_a import compare_tables, run_leakage_checks

DF = synthetic_daily("2017-01-01", "2026-03-31", seed=11)
MODELS = {"ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))}


def test_clean_pipeline_passes_every_check():
    res = run_leakage_checks(DF, MODELS).set_index("check")["passed"]
    assert res.all(), res


def _plant(monkeypatch, days_ahead):
    real = train_a.make_features

    def leaky(df, clim=None):
        X = real(df, clim)
        lookup = df.set_index("date")["tmax"]
        X["leak"] = (df["date"] + pd.Timedelta(days=days_ahead)).map(lookup).to_numpy()
        return X

    monkeypatch.setattr(train_a, "make_features", leaky)


def test_leak_of_the_answer_itself_is_caught(monkeypatch):
    _plant(monkeypatch, days_ahead=1)  # tomorrow's Tmax = the target
    res = run_leakage_checks(DF, MODELS).set_index("check")["passed"]
    assert not res["test_targets"]


def test_leak_from_further_ahead_is_caught(monkeypatch):
    _plant(monkeypatch, days_ahead=2)  # the day after the target
    res = run_leakage_checks(DF, MODELS).set_index("check")["passed"]
    assert not res["future_rows"]


def test_compare_tables_flags_differences():
    old = pd.DataFrame({"model": ["ridge", "persistence"], "mae": [1.917, 2.159], "rmse": [2.5, 2.9],
                        "mae_alert": [4.1, 3.5], "bias": [-0.1, 0.0]})
    new = old.copy()
    new.loc[0, "mae"] = 1.9175  # rounding: fine
    new.loc[1, "rmse"] = 3.1  # real difference
    cmp = compare_tables(new, old, ["model"])
    assert cmp["ok"].sum() == len(cmp) - 1
    assert cmp.loc[~cmp["ok"], "metric"].item() == "rmse"
