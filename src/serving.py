"""Shared prediction logic for the API (DEP-01) and the daily job (DEP-02). Owner: Chaima.

Both import this module, so the API and the job always produce the same numbers.
For now it serves a **dummy persistence model** (tomorrow's Tmax = today's Tmax).
DEP-05 will add the real models: ``load_models()`` will load ``models/model_A.pkl``,
``models/model_B.pkl`` and their metadata when they exist, and build the features with
``src/features.py`` (rule 3: no copied feature code).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.data.fetch import CITIES, FetchError, fetch_data, fetch_forecast, today_local

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
DATA_START = date(2017, 1, 1)
FORECAST_PAST_DAYS_MAX = 92  # Open-Meteo forecast API limit for past_days
SERVED_CITIES = ["tunis"]  # Tozeur and Sfax are stretch goals (D8)


class InvalidRequest(ValueError):
    """Bad city or date (the API turns it into HTTP 422)."""


class DataUnavailable(RuntimeError):
    """The data source is unreachable or the needed day is missing (HTTP 503)."""


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
@dataclass
class DummyPersistenceModel:
    """Placeholder until model_A / model_B exist (replaced in DEP-05).

    * Target A: tomorrow's Tmax = today's Tmax. Climatology is not known yet -> ``None``.
    * Target B: probability 1 if today is an alert day, else 0 (persistence rule).
    * ``alert_threshold_c`` is a PLACEHOLDER (env ``DUMMY_ALERT_THRESHOLD_C``) until the real
      threshold from training data is stored in model_B_meta.json.
    """

    alert_threshold_c: float = float(os.getenv("DUMMY_ALERT_THRESHOLD_C", "35.0"))
    decision_cutoff: float = 0.5
    version: str = "A:dummy_persistence|B:dummy_persistence"
    is_dummy: bool = True

    def predict(self, history: pd.DataFrame, as_of: date) -> dict:
        today = history.loc[history["date"] == pd.Timestamp(as_of)]
        if today.empty or pd.isna(today["tmax"].iloc[0]):
            raise DataUnavailable(f"No observed Tmax for {as_of}")
        tmax_today = float(today["tmax"].iloc[0])
        prob = 1.0 if tmax_today >= self.alert_threshold_c else 0.0
        return {
            "tmax_pred_c": round(tmax_today, 2),
            "climatology_c": None,
            "heat_alert_prob": prob,
            "heat_alert": prob >= self.decision_cutoff,
            "alert_threshold_c": self.alert_threshold_c,
        }


class ModelBundle:
    """Target A from ``model_a`` (dummy until MD-10/DEP-05), Target B from a trained model_B.

    Model B is loaded from ``models/model_B.pkl`` + ``model_B_meta.json`` (MD-11). Its features
    are built with the same builder as in training (``src.features`` once DP-02 is merged), so
    the API never copies feature code.
    """

    is_dummy = False

    def __init__(self, model_a, model_b, meta_b: dict, build_features):
        self.model_a = model_a
        self.model_b = model_b
        self.meta_b = meta_b
        self.build_features = build_features
        self.alert_threshold_c = float(meta_b["alert_threshold_c"])
        self.decision_cutoff = float(meta_b["decision_cutoff"])
        a_version = model_a.version.split("|")[0]
        self.version = f"{a_version}|{meta_b.get('model_version', 'B:' + meta_b.get('model_name', '?'))}"

    def predict(self, history: pd.DataFrame, as_of: date) -> dict:
        out = self.model_a.predict(history, as_of)  # Target A part
        df = history.sort_values("date").reset_index(drop=True)
        X = self.build_features(df)
        row = X.loc[(df["date"] == pd.Timestamp(as_of)).to_numpy(), self.meta_b["feature_columns"]]
        if row.empty or row.isna().any(axis=None):
            raise DataUnavailable(f"Not enough complete history before {as_of} to build the features")
        prob = float(self.model_b.predict_proba(row)[:, 1][0])
        out.update({
            "heat_alert_prob": round(prob, 4),
            "heat_alert": prob >= self.decision_cutoff,
            "alert_threshold_c": self.alert_threshold_c,
        })
        return out


def load_models(models_dir: Path | None = None):
    """Model bundle to serve: real model B when its files exist, dummy otherwise.

    Target A stays the dummy persistence model until model_A is saved (MD-10) and wired in
    DEP-05 by loading ``model_A.pkl`` + ``model_A_meta.json`` here in the same way.
    """
    models_dir = Path(models_dir or MODELS_DIR)
    dummy = DummyPersistenceModel()
    pkl, meta_path = models_dir / "model_B.pkl", models_dir / "model_B_meta.json"
    if not (pkl.exists() and meta_path.exists()):
        return dummy
    import joblib

    from src.feature_source import get_feature_builder

    meta_b = json.loads(meta_path.read_text())
    build, _, _ = get_feature_builder()
    return ModelBundle(dummy, joblib.load(pkl), meta_b, build)


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------
def latest_complete_day() -> date:
    return today_local() - timedelta(days=1)


def validate_request(city: str, as_of: date | None) -> tuple[str, date]:
    key = (city or "").lower().strip()
    if key not in CITIES:
        raise InvalidRequest(f"Unknown city '{city}'. Valid: {SERVED_CITIES}")
    if key not in SERVED_CITIES:
        raise InvalidRequest(f"No model for '{city}' yet (stretch goal). Valid: {SERVED_CITIES}")
    as_of = as_of or latest_complete_day()
    if as_of < DATA_START:
        raise InvalidRequest(f"as_of_date must be on or after {DATA_START}")
    if as_of > latest_complete_day():
        raise InvalidRequest(f"as_of_date must be a complete day, at the latest {latest_complete_day()}")
    return key, as_of


def get_history(city: str, as_of: date, lookback_days: int = 30) -> pd.DataFrame:
    """Daily rows up to ``as_of`` (enough for lags/rolling windows).

    Recent days come from the forecast API (live source, D6); older days from the archive.
    """
    try:
        age = (today_local() - as_of).days
        if age + 1 <= FORECAST_PAST_DAYS_MAX - lookback_days:
            df = fetch_forecast(city, past_days=age + lookback_days, forecast_days=1, retries=3)
        else:
            df = fetch_data(city, as_of - timedelta(days=lookback_days), as_of, save_dir=None, retries=3)
    except FetchError as exc:
        raise DataUnavailable(str(exc)) from exc
    return df[df["date"] <= pd.Timestamp(as_of)].reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Prediction (the API response of the Contracts sheet, section 3)
# --------------------------------------------------------------------------------------
def make_prediction(city: str, as_of: date, history: pd.DataFrame, model) -> dict:
    out = model.predict(history, as_of)
    return {
        "city": city,
        "as_of_date": as_of.isoformat(),
        "target_date": (as_of + timedelta(days=1)).isoformat(),
        **out,
        "model_version": model.version,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
