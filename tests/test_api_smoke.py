"""Smoke tests for the API skeleton (DEP-01), no network.

The full API test suite is DEP-03 (written by Zaineb, as an independent check).
"""

from datetime import timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app, get_history_provider, get_model
from src import serving
from src.data.synthetic import synthetic_daily


def fake_history(city, as_of):
    df = synthetic_daily(as_of - timedelta(days=30), as_of)
    df.loc[df["date"] == pd.Timestamp(as_of), "tmax"] = 36.4
    return df


def unreachable(city, as_of):
    raise serving.DataUnavailable("network down")


@pytest.fixture
def client():
    app.dependency_overrides[get_history_provider] = lambda: fake_history
    # pin the dummy model: these tests must not depend on a model_B.pkl present in models/
    app.dependency_overrides[get_model] = lambda: serving.DummyPersistenceModel(alert_threshold_c=35.0)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and "dummy" in r.json()["model_version"]


def test_predict_matches_contract(client):
    r = client.post("/predict", json={"city": "tunis", "as_of_date": "2025-07-15"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {
        "city", "as_of_date", "target_date", "tmax_pred_c", "climatology_c", "heat_alert_prob",
        "heat_alert", "alert_threshold_c", "model_version", "generated_at",
    }
    assert body["target_date"] == "2025-07-16"
    assert body["tmax_pred_c"] == 36.4  # persistence
    assert body["heat_alert"] is True and body["heat_alert_prob"] == 1.0


def test_default_as_of_is_latest_complete_day(client):
    r = client.post("/predict", json={"city": "tunis"})
    assert r.status_code == 200
    assert r.json()["as_of_date"] == serving.latest_complete_day().isoformat()


@pytest.mark.parametrize(
    "payload",
    [
        {"city": "paris"},
        {"city": "sfax"},  # stretch city, no model yet
        {"city": "tunis", "as_of_date": "not-a-date"},
        {"city": "tunis", "as_of_date": "2010-01-01"},
        {"city": "tunis", "as_of_date": "2999-01-01"},
        {"as_of_date": "2025-07-15"},
        {"city": "tunis", "extra": 1},
    ],
)
def test_invalid_input_returns_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_data_source_down_returns_503():
    app.dependency_overrides[get_history_provider] = lambda: unreachable
    app.dependency_overrides[get_model] = lambda: serving.DummyPersistenceModel()
    try:
        r = TestClient(app).post("/predict", json={"city": "tunis", "as_of_date": "2025-07-15"})
        assert r.status_code == 503
    finally:
        app.dependency_overrides.clear()
