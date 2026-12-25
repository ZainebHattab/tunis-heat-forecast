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


# --------------------------------------------------------------------------------------
# Climatology file (Contracts sheet, model_A_meta.json -> climatology_path)
# --------------------------------------------------------------------------------------
def save_climatology(clim, path: str | Path) -> Path:
    """Write a fitted Climatology as JSON: {"values": [365 floats], "calendar": "365, 29 Feb = 28 Feb"}.

    MD-10 can call this so the API reads exactly the climatology the model was trained with.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"values": [float(v) for v in clim.values], "calendar": "365 days, 29 Feb shares 28 Feb"}
    path.write_text(json.dumps(payload))
    return path


def load_climatology(path: str | Path):
    """Read a climatology saved as .json ({"values": [...]} or a plain list), .csv (365 values in
    the last column) or .pkl/.joblib (a Climatology object or an array)."""
    import numpy as np

    from src.climatology import N_DAYS, Climatology

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text())
        values = raw["values"] if isinstance(raw, dict) else raw
    elif suffix == ".csv":
        values = pd.read_csv(path).iloc[:, -1].to_numpy()
    elif suffix in (".pkl", ".joblib"):
        import joblib

        obj = joblib.load(path)
        if isinstance(obj, Climatology):
            return obj
        values = obj
    else:
        raise ValueError(f"Unknown climatology format: {path}")
    values = np.asarray(values, dtype=float)
    if values.shape != (N_DAYS,):
        raise ValueError(f"Climatology must have {N_DAYS} values, got {values.shape}")
    return Climatology(values)


# --------------------------------------------------------------------------------------
# Real models
# --------------------------------------------------------------------------------------
def _feature_row(features: pd.DataFrame, history: pd.DataFrame, as_of: date, columns: list[str]) -> pd.DataFrame:
    mask = (pd.to_datetime(history["date"]) == pd.Timestamp(as_of)).to_numpy()
    row = features.loc[mask, columns]
    if row.empty or row.isna().any(axis=None):
        raise DataUnavailable(f"Not enough complete history before {as_of} to build the features")
    return row


class ModelA:
    """Target A as trained in src/train_a.py: the model predicts the anomaly of Tmax(d+1) from the
    features of day d (``make_features(df, climatology)``); the forecast is
    ``climatology(d+1) + anomaly``."""

    def __init__(self, model, meta: dict, climatology):
        self.model, self.meta, self.climatology = model, meta, climatology
        self.version = meta.get("model_version") or f"A:{meta.get('model_name', 'model_A')}"

    def predict(self, history: pd.DataFrame, as_of: date) -> dict:
        from src.features import make_features

        df = history.sort_values("date").reset_index(drop=True)
        X = make_features(df, self.climatology)
        row = _feature_row(X, df, as_of, self.meta["feature_columns"])
        normal = float(self.climatology.predict([pd.Timestamp(as_of) + pd.Timedelta(days=1)])[0])
        anomaly = float(self.model.predict(row)[0])
        return {"tmax_pred_c": round(normal + anomaly, 2), "climatology_c": round(normal, 2)}


class ModelB:
    """Target B as trained in src/train_b.py (probability of an alert day tomorrow)."""

    def __init__(self, model, meta: dict, build_features):
        self.model, self.meta, self.build_features = model, meta, build_features
        self.alert_threshold_c = float(meta["alert_threshold_c"])
        self.decision_cutoff = float(meta["decision_cutoff"])
        self.version = meta.get("model_version") or f"B:{meta.get('model_name', 'model_B')}"

    def predict(self, history: pd.DataFrame, as_of: date) -> dict:
        df = history.sort_values("date").reset_index(drop=True)
        row = _feature_row(self.build_features(df), df, as_of, self.meta["feature_columns"])
        prob = float(self.model.predict_proba(row)[:, 1][0])
        return {"heat_alert_prob": round(prob, 4), "heat_alert": prob >= self.decision_cutoff,
                "alert_threshold_c": self.alert_threshold_c}


class ModelBundle:
    """Combines a Target A model and a Target B model; either may still be the dummy."""

    is_dummy = False

    def __init__(self, model_a, model_b):
        self.model_a, self.model_b = model_a, model_b
        a_version = model_a.version.split("|")[0]
        b_version = model_b.version.split("|")[-1]
        self.version = f"{a_version}|{b_version}"

    @property
    def alert_threshold_c(self) -> float:
        return self.model_b.alert_threshold_c

    @property
    def decision_cutoff(self) -> float:
        return self.model_b.decision_cutoff

    def predict(self, history: pd.DataFrame, as_of: date) -> dict:
        a = self.model_a.predict(history, as_of)
        b = self.model_b.predict(history, as_of)
        return {**b, "tmax_pred_c": a["tmax_pred_c"], "climatology_c": a.get("climatology_c")}


def _load_a(models_dir: Path):
    pkl, meta_path = models_dir / "model_A.pkl", models_dir / "model_A_meta.json"
    if not (pkl.exists() and meta_path.exists()):
        return None
    import joblib

    meta = json.loads(meta_path.read_text())
    clim_path = Path(meta["climatology_path"])
    if not clim_path.is_absolute() and not clim_path.exists():
        clim_path = models_dir / clim_path.name  # path saved relative to the repo or to models/
    return ModelA(joblib.load(pkl), meta, load_climatology(clim_path))


def _load_b(models_dir: Path):
    pkl, meta_path = models_dir / "model_B.pkl", models_dir / "model_B_meta.json"
    if not (pkl.exists() and meta_path.exists()):
        return None
    import joblib

    from src.feature_source import get_feature_builder

    build, _, _ = get_feature_builder()
    return ModelB(joblib.load(pkl), json.loads(meta_path.read_text()), build)


def load_models(models_dir: Path | None = None):
    """Model bundle to serve. Each target uses its real model when its files exist in ``models/``
    (model_A.pkl + model_A_meta.json + the climatology file; model_B.pkl + model_B_meta.json),
    else the dummy persistence model. ``GET /health`` shows which versions are served."""
    models_dir = Path(models_dir or MODELS_DIR)
    a, b = _load_a(models_dir), _load_b(models_dir)
    if a is None and b is None:
        return DummyPersistenceModel()
    dummy = DummyPersistenceModel()
    return ModelBundle(a or dummy, b or dummy)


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
