"""Fetch Open-Meteo data and aggregate it to the daily schema of the Contracts sheet.

Task DU-03 (owner: Chaima). Used by the pull notebook (DU-01), the source-gap check (DU-05)
and the daily job (DEP-02).

Usage from the command line::

    python -m src.data.fetch --city tunis --start 2017-01-01            # archive, to latest day
    python -m src.data.fetch --city tunis --source forecast --past-days 30

Daily schema (one row per city per local day, timezone Africa/Tunis)::

    date, city, tmax, tmin, tmean, humidity_mean, wind_max, pressure_mean,
    cloud_mean, precip_sum, n_hours, source
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

log = logging.getLogger(__name__)

TIMEZONE = "Africa/Tunis"
TZ = ZoneInfo(TIMEZONE)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Contracts sheet, section 1 (coordinates to confirm before use).
CITIES: dict[str, dict] = {
    "tunis": {"name": "Tunis", "latitude": 36.8065, "longitude": 10.1815},
    "tozeur": {"name": "Tozeur", "latitude": 33.92, "longitude": 8.13},
    "sfax": {"name": "Sfax", "latitude": 34.74, "longitude": 10.76},
}

HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "surface_pressure",
    "cloud_cover",
    "precipitation",
]

EXPECTED_UNITS = {
    "temperature_2m": "°C",
    "relative_humidity_2m": "%",
    "wind_speed_10m": "km/h",
    "surface_pressure": "hPa",
    "cloud_cover": "%",
    "precipitation": "mm",
}

# Contracts sheet, section 2: column order of the daily table.
DAILY_COLUMNS = [
    "date",
    "city",
    "tmax",
    "tmin",
    "tmean",
    "humidity_mean",
    "wind_max",
    "pressure_mean",
    "cloud_mean",
    "precip_sum",
    "n_hours",
    "source",
]

RETRY_STATUS = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    """Raised when Open-Meteo cannot be reached or returns an unusable answer."""


# --------------------------------------------------------------------------------------
# HTTP with retries
# --------------------------------------------------------------------------------------
def _get_json(
    url: str,
    params: dict,
    session: requests.Session | None = None,
    retries: int = 5,
    backoff: float = 1.5,
    timeout: float = 60.0,
) -> dict:
    """GET ``url`` and return the JSON body, retrying with exponential backoff.

    Retries on connection errors, timeouts, an unreadable (non-JSON) body and HTTP 429/5xx.
    A 4xx other than 429 is a bug
    in our request (bad parameter), so it fails at once.
    """
    http = session or requests.Session()
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = http.get(url, params=params, timeout=timeout)
            if resp.status_code in RETRY_STATUS:
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            if resp.status_code >= 400:
                raise FetchError(f"Open-Meteo returned HTTP {resp.status_code}: {resp.text[:300]}")
            return resp.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError, ValueError) as exc:
            # ValueError covers a body that is not valid JSON (e.g. a truncated response).
            last_error = exc
            if attempt == retries:
                break
            wait = backoff ** attempt
            log.warning("Attempt %d/%d failed (%s), retrying in %.1fs", attempt, retries, exc, wait)
            time.sleep(wait)
    raise FetchError(f"Open-Meteo unreachable after {retries} attempts: {last_error}")


# --------------------------------------------------------------------------------------
# Hourly -> daily
# --------------------------------------------------------------------------------------
def _city(city: str) -> dict:
    key = city.lower().strip()
    if key not in CITIES:
        raise ValueError(f"Unknown city '{city}'. Known: {sorted(CITIES)}")
    return CITIES[key]


def _parse_hourly(payload: dict) -> pd.DataFrame:
    """Turn an Open-Meteo JSON payload into an hourly DataFrame with a local ``time`` column."""
    if "hourly" not in payload:
        raise FetchError(f"No 'hourly' block in response: {str(payload)[:300]}")
    units = payload.get("hourly_units", {})
    for var, unit in EXPECTED_UNITS.items():
        if var in units and units[var] != unit:
            raise FetchError(f"Unexpected unit for {var}: {units[var]!r} (expected {unit!r})")
    hourly = pd.DataFrame(payload["hourly"])
    missing = [v for v in ["time", *HOURLY_VARS] if v not in hourly.columns]
    if missing:
        raise FetchError(f"Missing hourly variables in response: {missing}")
    # With timezone=Africa/Tunis the API returns naive local timestamps.
    hourly["time"] = pd.to_datetime(hourly["time"])
    return hourly[["time", *HOURLY_VARS]]


def drop_incomplete_tail(daily: pd.DataFrame, hourly: pd.DataFrame, expected_hours: int = 24) -> pd.DataFrame:
    """Drop the trailing days with fewer than ``expected_hours`` valid ``temperature_2m`` hours.

    The archive is published with a delay: its last day(s) come back as 24 hourly rows whose
    values are still null, so ``n_hours`` (a row count) is 24 even though the day is partly
    empty. A partial day gives a biased ``tmax`` (the hottest hours may be missing), so valid
    temperature hours are counted from the hourly table. Only the *tail* is removed: an
    incomplete day in the middle is kept (see ``missing_hours_report``), because removing it
    would leave a gap in the calendar and shift every lag feature.
    """
    valid = hourly.groupby(hourly["time"].dt.normalize())["temperature_2m"].count()
    complete = daily["date"].map(valid).fillna(0) >= expected_hours
    if not complete.any():
        return daily.iloc[0:0].copy()
    last_complete = complete[complete].index[-1]
    dropped = daily.loc[daily.index > last_complete]
    if len(dropped):
        log.warning(
            "Dropping %d incomplete trailing day(s): %s",
            len(dropped),
            ", ".join(f"{d.date()} ({int(valid.get(d, 0))} valid hours)" for d in dropped["date"]),
        )
    return daily.loc[daily.index <= last_complete].reset_index(drop=True)


def aggregate_daily(hourly: pd.DataFrame, city: str, source: str) -> pd.DataFrame:
    """Aggregate hourly rows to one row per local calendar day (Contracts sheet, section 2).

    ``n_hours`` is the number of hourly rows of the day (24 expected; any other value must be
    flagged). Days where ``temperature_2m`` is missing for every hour (the tail of the archive,
    not published yet) are dropped. Hours with missing values inside a day are reported by
    :func:`missing_hours_report`.
    """
    df = hourly.copy()
    df["date"] = df["time"].dt.date
    g = df.groupby("date", sort=True)
    daily = pd.DataFrame(
        {
            "tmax": g["temperature_2m"].max(),
            "tmin": g["temperature_2m"].min(),
            "tmean": g["temperature_2m"].mean(),
            "humidity_mean": g["relative_humidity_2m"].mean(),
            "wind_max": g["wind_speed_10m"].max(),
            "pressure_mean": g["surface_pressure"].mean(),
            "cloud_mean": g["cloud_cover"].mean(),
            "precip_sum": g["precipitation"].sum(min_count=1),
            "n_hours": g["time"].count().astype(int),
            "_valid_temp_hours": g["temperature_2m"].count().astype(int),
        }
    ).reset_index()
    daily = daily[daily["_valid_temp_hours"] > 0].copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily["city"] = city
    daily["source"] = source
    return daily[DAILY_COLUMNS].reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def missing_hours_report(hourly: pd.DataFrame) -> pd.DataFrame:
    """Per day and variable, the number of hourly rows with a missing value (only non-zero rows)."""
    df = hourly.copy()
    df["date"] = df["time"].dt.date
    miss = df.groupby("date")[HOURLY_VARS].apply(lambda g: g.isna().sum())
    miss = miss[miss.sum(axis=1) > 0]
    return miss.reset_index()


def _year_chunks(start: date, end: date):
    """Split [start, end] into calendar-year chunks (keeps each request small)."""
    cur = start
    while cur <= end:
        chunk_end = min(date(cur.year, 12, 31), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def _to_date(d) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return date.fromisoformat(str(d))


def today_local() -> date:
    return datetime.now(TZ).date()


def fetch_hourly(
    city: str,
    start,
    end,
    session: requests.Session | None = None,
    model: str | None = None,
    **retry_kwargs,
) -> pd.DataFrame:
    """Hourly archive (reanalysis) data for ``city`` between two dates, inclusive."""
    c = _city(city)
    start_d, end_d = _to_date(start), _to_date(end)
    if start_d > end_d:
        raise ValueError(f"start {start_d} is after end {end_d}")
    frames = []
    for s, e in _year_chunks(start_d, end_d):
        params = {
            "latitude": c["latitude"],
            "longitude": c["longitude"],
            "start_date": s.isoformat(),
            "end_date": e.isoformat(),
            "hourly": ",".join(HOURLY_VARS),
            "timezone": TIMEZONE,
            "wind_speed_unit": "kmh",
        }
        if model:  # e.g. "ecmwf_ifs"; None keeps the API default (best_match)
            params["models"] = model
        log.info("Archive %s %s -> %s", city, s, e)
        frames.append(_parse_hourly(_get_json(ARCHIVE_URL, params, session, **retry_kwargs)))
    hourly = pd.concat(frames, ignore_index=True)
    return hourly.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def fetch_data(
    city: str,
    start,
    end=None,
    save_dir: str | Path | None = "data",
    session: requests.Session | None = None,
    model: str | None = None,
    **retry_kwargs,
) -> pd.DataFrame:
    """Fetch archive data for ``city`` and return the daily table in the agreed schema.

    Parameters
    ----------
    city : city key from the Contracts sheet (``tunis``, ``tozeur``, ``sfax``).
    start, end : first and last local day (ISO string or date). ``end`` defaults to today;
        days the archive has not published yet are simply absent from the result, and a
        partly published last day (fewer than 24 valid temperature hours) is dropped (see ``drop_incomplete_tail``).
    save_dir : folder for the Parquet files (``<city>_hourly.parquet`` and
        ``<city>_daily.parquet``). ``None`` disables saving.
    session : optional ``requests.Session`` (used by the tests to mock the API).
    model : optional Open-Meteo ``models`` value (e.g. ``"ecmwf_ifs"``). ``None`` keeps the
        API default. Check the real response and document which model was used.
    """
    end = end or today_local()
    hourly = fetch_hourly(city, start, end, session=session, model=model, **retry_kwargs)
    daily = aggregate_daily(hourly, city=city.lower(), source="archive")
    daily = drop_incomplete_tail(daily, hourly)
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        hourly.to_parquet(out / f"{city.lower()}_hourly.parquet", index=False)
        daily.to_parquet(out / f"{city.lower()}_daily.parquet", index=False)
        log.info("Saved %d hourly and %d daily rows to %s", len(hourly), len(daily), out)
    return daily


def fetch_forecast(
    city: str,
    past_days: int = 7,
    forecast_days: int = 2,
    session: requests.Session | None = None,
    **retry_kwargs,
) -> pd.DataFrame:
    """Daily table from the Forecast API: the last ``past_days`` days plus the coming days.

    This is the live source of the daily job (decision D6). Rows up to yesterday are
    Open-Meteo's best analysis of the past; today and later rows are forecasts. The
    ``source`` column is ``forecast`` so the train/serve gap can be measured (DU-05).
    """
    c = _city(city)
    params = {
        "latitude": c["latitude"],
        "longitude": c["longitude"],
        "hourly": ",".join(HOURLY_VARS),
        "timezone": TIMEZONE,
        "wind_speed_unit": "kmh",
        "past_days": int(past_days),
        "forecast_days": int(forecast_days),
    }
    hourly = _parse_hourly(_get_json(FORECAST_URL, params, session, **retry_kwargs))
    return aggregate_daily(hourly, city=city.lower(), source="forecast")


def load_daily(city: str = "tunis", data_dir: str | Path = "data") -> pd.DataFrame:
    """Read the daily Parquet written by :func:`fetch_data`."""
    df = pd.read_parquet(Path(data_dir) / f"{city.lower()}_daily.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def _main() -> None:
    p = argparse.ArgumentParser(description="Fetch Open-Meteo data in the project schema")
    p.add_argument("--city", default="tunis")
    p.add_argument("--source", choices=["archive", "forecast"], default="archive")
    p.add_argument("--start", default="2017-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--past-days", type=int, default=30)
    p.add_argument("--out", default="data")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.source == "archive":
        df = fetch_data(args.city, args.start, args.end, save_dir=args.out)
    else:
        df = fetch_forecast(args.city, past_days=args.past_days, forecast_days=1)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        df.to_parquet(Path(args.out) / f"{args.city}_daily_forecast.parquet", index=False)
    print(df.tail())
    print(f"{len(df)} days, {df['date'].min().date()} -> {df['date'].max().date()}")


if __name__ == "__main__":
    _main()
