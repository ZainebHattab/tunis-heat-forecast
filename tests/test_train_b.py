"""Tests for Target B modelling (MD-07 to MD-11) and the features it uses. Synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data.synthetic import synthetic_daily
from src.features import FEATURE_COLUMNS, make_features
from src.threshold import provisional_splits
from src.train_b import Candidate, check_saved_model, choose_cutoff, metrics_at, run_experiment


def test_features_use_no_future_rows():
    df = synthetic_daily("2024-01-01", "2024-03-31")
    X = make_features(df)
    assert list(X.columns) == FEATURE_COLUMNS
    i = 40
    assert X.loc[i, "tmax_lag1"] == df.loc[i, "tmax"]
    assert X.loc[i, "tmax_lag2"] == df.loc[i - 1, "tmax"]
    assert X.loc[i, "tmax_lag7"] == df.loc[i - 6, "tmax"]
    assert X.loc[i, "tmax_roll3"] == pytest.approx(df.loc[i - 2 : i, "tmax"].mean())
    # changing a future day must not change today's features
    df2 = df.copy()
    df2.loc[i + 1 :, ["tmax", "humidity_mean", "pressure_mean"]] = 99.0
    pd.testing.assert_series_equal(make_features(df2).loc[i], X.loc[i])
    assert X[["doy_sin", "doy_cos"]].abs().max().max() <= 1


def test_features_gap_gives_nan():
    df = synthetic_daily("2024-01-01", "2024-01-20").drop(index=10).reset_index(drop=True)
    X = make_features(df)
    assert np.isnan(X.loc[10, "tmax_lag2"])  # 2024-01-12's previous day is missing


def test_choose_cutoff_prefers_recall_at_min_precision():
    y = np.array([0, 0, 0, 0, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.8, 0.9])
    cut, rule = choose_cutoff(y, p, min_precision=0.5)
    assert rule.startswith("max recall")
    m = metrics_at(y, p, cut)
    assert m["precision"] >= 0.5 and m["recall"] == 1.0


def test_run_experiment_end_to_end(tmp_path):
    df = synthetic_daily("2017-01-01", "2022-12-31")
    cands = [Candidate("logreg", "logreg_C1.0_balanced", {"C": 1.0, "class_weight": "balanced"}),
             Candidate("random_forest", "rf_leaf10_balanced",
                       {"min_samples_leaf": 10, "class_weight": "balanced_subsample"})]
    s = run_experiment(df, splits=list(provisional_splits(df, n_test_years=2)), candidates=cands,
                       out_dir=tmp_path / "reports", models_dir=tmp_path / "models", use_mlflow=False)
    assert s["provisional"] is False
    assert set(s["best_per_family"]) == {"logreg", "random_forest"}
    per_fold = pd.read_csv(tmp_path / "reports" / "metrics_B_by_fold.csv")
    assert set(per_fold["model"]) == {"logreg", "random_forest", "persistence", "climatology"}
    assert per_fold["pr_auc"].between(0, 1).all()
    for f in ["reliability_B", "pr_curves_B", "confusion_B", "feature_importance_B"]:
        assert (tmp_path / "reports" / "figures" / f"{f}.png").exists()
    meta = json.loads((tmp_path / "models" / "model_B_meta.json").read_text())
    for key in ["target", "feature_columns", "city", "train_start", "train_end", "alert_threshold_c",
                "decision_cutoff", "library_versions", "mlflow_run_id", "features_git_commit"]:
        assert key in meta
    assert meta["feature_columns"] == FEATURE_COLUMNS
    assert 0 < meta["decision_cutoff"] < 1
    assert check_saved_model(df, tmp_path / "models")


def test_holdout_year_is_scored_with_the_real_splits(tmp_path):
    from src.splits import walk_forward_splits

    df = synthetic_daily("2017-01-01", "2026-09-30")
    cands = [Candidate("logreg", "logreg_C1.0_balanced", {"C": 1.0, "class_weight": "balanced"})]
    s = run_experiment(df, splits=list(walk_forward_splits(df)), candidates=cands,
                       out_dir=tmp_path / "reports", models_dir=tmp_path / "models", use_mlflow=False)
    h = s["holdout"]
    assert h["holdout_start"] == "2026-01-01"
    assert (tmp_path / "reports" / "holdout_B.csv").exists()
    assert 0 <= h["f1"] <= 1 and h["alert_days"] > 0
    assert s["provisional"] is False
