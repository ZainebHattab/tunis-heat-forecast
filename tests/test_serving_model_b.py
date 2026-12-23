"""DEP-05 (partial): the API serves a trained model B when its files exist."""

from datetime import timedelta

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app, get_history_provider, get_model
from src import serving
from src.data.synthetic import synthetic_daily
from src.threshold import provisional_splits
from src.train_b import Candidate, run_experiment


def test_api_uses_trained_model_b(tmp_path):
    df = synthetic_daily("2017-01-01", "2022-12-31")
    cand = [Candidate("logreg", "logreg_C1.0_balanced", {"C": 1.0, "class_weight": "balanced"})]
    run_experiment(df, splits=list(provisional_splits(df, n_test_years=2)), candidates=cand,
                   out_dir=tmp_path / "reports", models_dir=tmp_path / "models", use_mlflow=False)
    bundle = serving.load_models(tmp_path / "models")
    assert isinstance(bundle, serving.ModelBundle)
    assert bundle.version.startswith("A:dummy_persistence|B:logreg")

    def history(city, as_of):
        return df[(df["date"] <= pd.Timestamp(as_of)) & (df["date"] > pd.Timestamp(as_of - timedelta(days=30)))]

    app.dependency_overrides[get_model] = lambda: bundle
    app.dependency_overrides[get_history_provider] = lambda: history
    try:
        client = TestClient(app)
        r = client.post("/predict", json={"city": "tunis", "as_of_date": "2022-07-20"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert 0 <= body["heat_alert_prob"] <= 1
        assert body["heat_alert"] == (body["heat_alert_prob"] >= bundle.decision_cutoff)
        assert body["alert_threshold_c"] == bundle.alert_threshold_c
        assert "logreg" in client.get("/health").json()["model_version"]
    finally:
        app.dependency_overrides.clear()


def test_no_model_files_gives_dummy(tmp_path):
    assert isinstance(serving.load_models(tmp_path), serving.DummyPersistenceModel)
