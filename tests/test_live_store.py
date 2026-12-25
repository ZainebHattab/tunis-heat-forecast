"""DEP-09: the dashboard can read the live store locally or from the data branch."""

from datetime import date, timedelta

import pytest

from dashboard import live_store
from pipeline.daily_job import run
from src.data.synthetic import synthetic_daily
from src.serving import DummyPersistenceModel


def fill_store(path, days=5):
    df = synthetic_daily("2026-05-01", "2026-07-31")

    def fetch(city, past_days, forecast_days):
        return df.assign(source="forecast")

    for k in range(days):
        run("tunis", path, date(2026, 7, 10) + timedelta(days=k), fetch, DummyPersistenceModel())


def test_local_store_is_read_and_errors_are_computed(tmp_path):
    store = tmp_path / "predictions.sqlite"
    fill_store(store)
    df = live_store.load_predictions(local_path=store)
    assert len(df) == 5
    err = live_store.rolling_errors(df)
    assert len(err) == 4  # the last target day is not observed yet
    assert (err["model_abs_error"] >= 0).all() and err["model_mae_rolling"].notna().all()


def test_remote_store_is_downloaded_when_no_local_file(tmp_path, monkeypatch):
    store = tmp_path / "predictions.sqlite"
    fill_store(store, days=2)

    class Resp:
        content = store.read_bytes()

        def raise_for_status(self):
            pass

    monkeypatch.setattr(live_store.requests, "get", lambda url, timeout: Resp())
    df = live_store.load_predictions(local_path=tmp_path / "missing.sqlite", url="https://example.invalid/x")
    assert len(df) == 2


def test_non_sqlite_download_is_rejected(monkeypatch):
    class Resp:
        content = b"404: Not Found"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(live_store.requests, "get", lambda url, timeout: Resp())
    with pytest.raises(ValueError):
        live_store.download_store("https://example.invalid/x")
