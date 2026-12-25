"""Read the live store for the dashboard, locally or on Streamlit Community Cloud (DEP-09).

    from dashboard.live_store import load_predictions
    df = load_predictions()          # local store/predictions.sqlite if it exists, else GitHub

On Streamlit Cloud there is no local store: the file is downloaded from the `data` branch,
where the daily job commits it (pipeline/daily_job.py, .github/workflows/daily.yml). The repo
is public, so no token is needed. Set LIVE_STORE_URL to read another fork or branch.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import requests

from pipeline.store import read_predictions

DEFAULT_URL = "https://raw.githubusercontent.com/ZainebHattab/tunis-heat-forecast/data/predictions.sqlite"
LOCAL_PATH = Path("store/predictions.sqlite")


def store_url() -> str:
    return os.getenv("LIVE_STORE_URL", DEFAULT_URL)


def download_store(url: str | None = None, timeout: float = 30.0) -> Path:
    """Download the SQLite file to a temporary path and return it."""
    r = requests.get(url or store_url(), timeout=timeout)
    r.raise_for_status()
    if not r.content.startswith(b"SQLite format 3"):
        raise ValueError(f"{url or store_url()} is not a SQLite file (does the data branch exist yet?)")
    path = Path(tempfile.gettempdir()) / "tunis_heat_predictions.sqlite"
    path.write_bytes(r.content)
    return path


def load_predictions(city: str = "tunis", local_path: Path = LOCAL_PATH, url: str | None = None) -> pd.DataFrame:
    """All stored predictions for ``city``, newest target date last.

    Uses the local store when it exists (running the dashboard next to the daily job),
    otherwise the copy on the data branch. In Streamlit, wrap it with ``st.cache_data(ttl=3600)``
    so the file is downloaded at most once an hour.
    """
    path = local_path if Path(local_path).exists() else download_store(url)
    return read_predictions(path, city=city)


def rolling_errors(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Daily absolute errors of our model and of Open-Meteo's forecast, with rolling means.

    Only days whose observed Tmax is known; one row per target date (the latest run).
    """
    d = (df.dropna(subset=["observed_tmax_c"]).sort_values(["target_date", "run_date"])
         .drop_duplicates("target_date", keep="last").set_index("target_date"))
    out = pd.DataFrame({
        "model_abs_error": (d["pred_tmax_c"] - d["observed_tmax_c"]).abs(),
        "openmeteo_abs_error": (d["openmeteo_forecast_tmax_c"] - d["observed_tmax_c"]).abs(),
    })
    out["model_mae_rolling"] = out["model_abs_error"].rolling(window, min_periods=1).mean()
    out["openmeteo_mae_rolling"] = out["openmeteo_abs_error"].rolling(window, min_periods=1).mean()
    return out
