"""Tests for src/train_a.py (MD-04). Synthetic data."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.data.synthetic import synthetic_daily
from src.splits import walk_forward_splits
from src.train_a import evaluate, predict_fold

MODELS = {"linear": LinearRegression}


def data():
    return synthetic_daily("2017-01-01", "2026-03-31")


def test_evaluate_shapes_and_alert_days():
    preds, by_fold, table, by_season = evaluate(data(), MODELS)
    assert len(by_fold) == 9  # 3 folds x (2 baselines + 1 model)
    assert set(table.index) == {"persistence", "climatology", "linear"}
    assert set(by_season["season"]) == {"DJF", "MAM", "JJA", "SON"}
    assert preds.groupby(["fold", "date"]).size().eq(3).all()  # same days for every model


def test_default_ridge_chooses_alpha_and_beats_climatology():
    _, by_fold, table, _ = evaluate(data())
    assert by_fold.loc[by_fold["model"] == "ridge", "params"].str.contains("alpha").all()
    assert table.loc["ridge", "mae"] < table.loc["climatology", "mae"]


def test_persistence_predicts_the_previous_day():
    df = data()
    preds, *_ = evaluate(df, {})
    rows = preds[preds["model"] == "persistence"]
    previous = (rows["date"] - pd.Timedelta(days=1)).map(df.set_index("date")["tmax"])
    np.testing.assert_allclose(rows["y_pred"], previous)


def test_test_values_do_not_change_the_fit():
    """Changing the last test day changes no earlier prediction."""
    df = data()
    train, test = next(iter(walk_forward_splits(df)))
    before = predict_fold(df, train, test, MODELS)
    df.loc[test[-1], "tmax"] = 99.0
    after = predict_fold(df, train, test, MODELS)
    last = before["date"].max()
    pd.testing.assert_series_equal(
        before.loc[before["date"] < last, "y_pred"], after.loc[after["date"] < last, "y_pred"]
    )
