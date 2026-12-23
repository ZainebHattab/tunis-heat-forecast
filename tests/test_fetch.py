"""Tests for src/data/fetch.py (DU-03), with a mocked Open-Meteo API: no network needed."""

import pandas as pd
import pytest
import requests

from src.data import fetch
from src.data.fetch import DAILY_COLUMNS, FetchError, aggregate_daily, fetch_data, fetch_forecast
from src.data.synthetic import synthetic_payload


class FakeResponse:
    def __init__(self, payload=None, status=200):
        self._payload = payload
        self.status_code = status
        self.text = str(payload)

    def json(self):
        return self._payload


class FakeSession:
    """Returns the queued responses in order and records the request parameters."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)


def test_fetch_data_returns_contract_schema(tmp_path):
    session = FakeSession([FakeResponse(synthetic_payload("2024-07-01", days=3))])
    df = fetch_data("tunis", "2024-07-01", "2024-07-03", save_dir=tmp_path, session=session)

    assert list(df.columns) == DAILY_COLUMNS
    assert len(df) == 3
    assert df["date"].is_unique and df["date"].is_monotonic_increasing
    assert (df["n_hours"] == 24).all()
    assert (df["city"] == "tunis").all() and (df["source"] == "archive").all()
    assert (df["tmax"] >= df["tmean"]).all() and (df["tmean"] >= df["tmin"]).all()

    url, params = session.calls[0]
    assert url == fetch.ARCHIVE_URL
    assert params["timezone"] == "Africa/Tunis"
    assert params["start_date"] == "2024-07-01" and params["end_date"] == "2024-07-03"

    assert (tmp_path / "tunis_daily.parquet").exists()
    assert (tmp_path / "tunis_hourly.parquet").exists()
    back = pd.read_parquet(tmp_path / "tunis_daily.parquet")
    assert len(back) == 3


def test_daily_aggregation_rules():
    payload = synthetic_payload("2024-07-01", days=1)
    hourly = fetch._parse_hourly(payload)
    day = aggregate_daily(hourly, "tunis", "archive").iloc[0]
    temps = payload["hourly"]["temperature_2m"]
    assert day["tmax"] == pytest.approx(max(temps))
    assert day["tmin"] == pytest.approx(min(temps))
    assert day["tmean"] == pytest.approx(sum(temps) / 24)
    assert day["wind_max"] == pytest.approx(max(payload["hourly"]["wind_speed_10m"]))


def test_missing_hours_are_counted_and_empty_days_dropped():
    # last day fully missing (not yet published) and 3 hours missing on the day before
    payload = synthetic_payload("2024-07-01", days=3, missing_last_hours=27)
    daily = aggregate_daily(fetch._parse_hourly(payload), "tunis", "archive")
    assert len(daily) == 2
    assert daily["n_hours"].tolist() == [24, 24]  # rows are counted, even with missing values
    rep = fetch.missing_hours_report(fetch._parse_hourly(payload))
    assert rep.set_index("date")["temperature_2m"].tolist() == [3, 24]


def test_n_hours_counts_rows_and_flags_short_days():
    payload = synthetic_payload("2024-07-01", days=2)
    for var in ["time", *fetch.HOURLY_VARS]:
        payload["hourly"][var] = payload["hourly"][var][:-2]  # day 2 has only 22 rows
    daily = aggregate_daily(fetch._parse_hourly(payload), "tunis", "archive")
    assert daily["n_hours"].tolist() == [24, 22]


def test_retries_then_succeeds():
    session = FakeSession(
        [
            requests.ConnectionError("boom"),
            FakeResponse({"error": True}, status=503),
            FakeResponse(synthetic_payload("2024-07-01", days=1)),
        ]
    )
    df = fetch_data("tunis", "2024-07-01", "2024-07-01", save_dir=None, session=session)
    assert len(df) == 1
    assert len(session.calls) == 3


def test_gives_up_after_retries():
    session = FakeSession([requests.Timeout("slow")] * 3)
    with pytest.raises(FetchError):
        fetch_data("tunis", "2024-07-01", "2024-07-01", save_dir=None, session=session, retries=3)


def test_client_error_is_not_retried():
    session = FakeSession([FakeResponse({"reason": "bad"}, status=400)])
    with pytest.raises(FetchError):
        fetch_data("tunis", "2024-07-01", "2024-07-01", save_dir=None, session=session)
    assert len(session.calls) == 1


def test_long_range_is_split_by_year():
    session = FakeSession(
        [FakeResponse(synthetic_payload("2023-12-31", days=1)), FakeResponse(synthetic_payload("2024-01-01", days=1))]
    )
    df = fetch_data("tunis", "2023-12-31", "2024-01-01", save_dir=None, session=session)
    assert len(session.calls) == 2
    assert len(df) == 2


def test_unknown_city_and_wrong_unit():
    with pytest.raises(ValueError):
        fetch_data("paris", "2024-07-01", "2024-07-01", save_dir=None, session=FakeSession([]))
    payload = synthetic_payload("2024-07-01", days=1)
    payload["hourly_units"]["wind_speed_10m"] = "m/s"
    with pytest.raises(FetchError):
        fetch_data("tunis", "2024-07-01", "2024-07-01", save_dir=None, session=FakeSession([FakeResponse(payload)]))


def test_fetch_forecast_marks_source():
    session = FakeSession([FakeResponse(synthetic_payload("2024-07-01", days=3))])
    df = fetch_forecast("tunis", past_days=1, forecast_days=2, session=session)
    assert (df["source"] == "forecast").all()
    url, params = session.calls[0]
    assert url == fetch.FORECAST_URL and params["past_days"] == 1
