"""DEP-05: the API and the daily job serve model A (and model B) from their saved files.

Model A is built here exactly as src/train_a.py builds it (anomaly target, climatology fitted
on the training rows, features with the anomaly column) and saved in the Contracts format,
so the test fails if serving and training ever disagree.
"""

import json
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from api.main import app, get_history_provider, get_model
from pipeline.daily_job import run as run_job
from pipeline.store import read_predictions
from src import serving
from src.climatology import fit_climatology
from src.data.synthetic import synthetic_daily
from src.features import ANOMALY_COLUMN, FEATURE_COLUMNS, make_features
from src.splits import walk_forward_splits
from src.threshold import compute_threshold
from src.train_b import Candidate, run_experiment

DF = synthetic_daily("2017-01-01", "2025-12-31", seed=7)


def save_model_a(models_dir, df=DF):
    """Same steps as train_a.predict_fold, on all rows, then saved per the Contracts sheet."""
    clim = fit_climatology(df)
    X = make_features(df, clim)
    cols = [*FEATURE_COLUMNS, ANOMALY_COLUMN]
    nxt = (df["date"] + pd.Timedelta(days=1)).map(df.set_index("date")["tmax"])
    anomaly = nxt.to_numpy() - clim.predict(df["date"] + pd.Timedelta(days=1))
    ok = X.notna().all(axis=1).to_numpy() & ~np.isnan(anomaly)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X[cols][ok], anomaly[ok])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "model_A.pkl")
    serving.save_climatology(clim, models_dir / "climatology_A.json")
    meta = {"target": "A", "model_name": "ridge", "model_version": "A:ridge",
            "feature_columns": cols, "city": "tunis",
            "train_start": str(df["date"].min().date()), "train_end": str(df["date"].max().date()),
            "climatology_path": "models/climatology_A.json",
            "alert_threshold_c": round(compute_threshold(df), 2),
            "library_versions": {}, "mlflow_run_id": None, "features_git_commit": None}
    (models_dir / "model_A_meta.json").write_text(json.dumps(meta))
    return model, clim, cols


def by_hand(model, clim, cols, as_of):
    X = make_features(DF, clim)
    row = X.loc[(DF["date"] == pd.Timestamp(as_of)).to_numpy(), cols]
    target = pd.Timestamp(as_of) + pd.Timedelta(days=1)
    return float(clim.predict([target])[0] + model.predict(row)[0]), float(clim.predict([target])[0])


def history(city, as_of):
    return DF[(DF["date"] <= pd.Timestamp(as_of)) & (DF["date"] > pd.Timestamp(as_of - timedelta(days=30)))]


@pytest.fixture
def client_with(tmp_path):
    def make(models_dir):
        app.dependency_overrides[get_model] = lambda: serving.load_models(models_dir)
        app.dependency_overrides[get_history_provider] = lambda: history
        return TestClient(app)

    yield make
    app.dependency_overrides.clear()


def test_climatology_file_roundtrip(tmp_path):
    clim = fit_climatology(DF)
    loaded = serving.load_climatology(serving.save_climatology(clim, tmp_path / "c.json"))
    assert np.allclose(loaded.values, clim.values)
    pd.DataFrame({"doy": range(1, 366), "tmax_normal": clim.values}).to_csv(tmp_path / "c.csv", index=False)
    assert np.allclose(serving.load_climatology(tmp_path / "c.csv").values, clim.values)
    joblib.dump(clim, tmp_path / "c.pkl")
    assert np.allclose(serving.load_climatology(tmp_path / "c.pkl").values, clim.values)
    with pytest.raises(ValueError):
        serving.load_climatology(serving.save_climatology(type(clim)(clim.values[:300]), tmp_path / "bad.json"))


def test_predict_matches_a_by_hand_prediction_for_a_known_day(tmp_path, client_with):
    model, clim, cols = save_model_a(tmp_path / "models")
    client = client_with(tmp_path / "models")
    body = client.post("/predict", json={"city": "tunis", "as_of_date": "2025-07-20"}).json()
    expected, normal = by_hand(model, clim, cols, date(2025, 7, 20))
    assert body["tmax_pred_c"] == pytest.approx(expected, abs=0.006)
    assert body["climatology_c"] == pytest.approx(normal, abs=0.006)
    assert body["model_version"].startswith("A:ridge|B:dummy")  # no model B saved yet


def test_both_real_models_are_served_together(tmp_path, client_with):
    models = tmp_path / "models"
    save_model_a(models)
    cands = [Candidate("logreg", "logreg_C1.0_balanced", {"C": 1.0, "class_weight": "balanced"})]
    run_experiment(DF, splits=list(walk_forward_splits(DF)), candidates=cands,
                   out_dir=tmp_path / "reports", models_dir=models, use_mlflow=False)
    client = client_with(models)
    assert client.get("/health").json()["model_version"].startswith("A:ridge|B:logreg")
    body = client.post("/predict", json={"city": "tunis", "as_of_date": "2025-08-01"}).json()
    meta_b = json.loads((models / "model_B_meta.json").read_text())
    assert body["alert_threshold_c"] == meta_b["alert_threshold_c"]
    assert body["heat_alert"] == (body["heat_alert_prob"] >= meta_b["decision_cutoff"])
    assert body["climatology_c"] is not None


def test_daily_job_switches_to_real_models_and_stores_the_version(tmp_path):
    models = tmp_path / "models"
    model, clim, cols = save_model_a(models)
    run_date = date(2025, 7, 21)

    def fake_fetch(city, past_days, forecast_days):
        d = DF[(DF["date"] >= pd.Timestamp(run_date - timedelta(days=past_days)))
               & (DF["date"] <= pd.Timestamp(run_date + timedelta(days=forecast_days - 1)))].copy()
        return d.assign(source="forecast")

    run_job("tunis", tmp_path / "p.sqlite", run_date, fake_fetch, serving.load_models(models))
    row = read_predictions(tmp_path / "p.sqlite").iloc[0]
    assert row["model_version"].startswith("A:ridge")
    assert row["pred_tmax_c"] == pytest.approx(by_hand(model, clim, cols, date(2025, 7, 20))[0], abs=0.006)
