"""Live store: SQLite table ``predictions`` (Contracts sheet, section 4). DEP-02, owner: Chaima.

Primary key (run_date, city, target_date): re-running the job on the same day updates the
row instead of adding a duplicate (idempotent upsert, decision D10).

Two columns are added to the contract (to confirm with a PR + Sync log line):
``alert_threshold_c`` (needed to compute observed_alert with the threshold the prediction
used) and ``as_of_date``. Plus bookkeeping: ``input_source``, ``created_at``, ``updated_at``.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    run_date                   TEXT    NOT NULL,
    city                       TEXT    NOT NULL,
    target_date                TEXT    NOT NULL,
    as_of_date                 TEXT    NOT NULL,
    pred_tmax_c                REAL,
    pred_alert_prob            REAL,
    pred_alert                 INTEGER,
    alert_threshold_c          REAL,
    model_version              TEXT,
    openmeteo_forecast_tmax_c  REAL,
    observed_tmax_c            REAL,
    observed_alert             INTEGER,
    input_source               TEXT,
    created_at                 TEXT    NOT NULL,
    updated_at                 TEXT    NOT NULL,
    PRIMARY KEY (run_date, city, target_date)
);
"""

PRED_FIELDS = [
    "as_of_date", "pred_tmax_c", "pred_alert_prob", "pred_alert", "alert_threshold_c",
    "model_version", "openmeteo_forecast_tmax_c", "input_source",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def upsert_prediction(conn: sqlite3.Connection, row: dict) -> None:
    """Insert a prediction, or update it if (run_date, city, target_date) already exists.
    Observed values already filled are kept."""
    now = _now()
    values = {k: row.get(k) for k in ["run_date", "city", "target_date", *PRED_FIELDS]}
    if values["pred_alert"] is not None:
        values["pred_alert"] = int(bool(values["pred_alert"]))
    cols = list(values)
    sql = f"""
        INSERT INTO predictions ({", ".join(cols)}, created_at, updated_at)
        VALUES ({", ".join("?" for _ in cols)}, ?, ?)
        ON CONFLICT(run_date, city, target_date) DO UPDATE SET
        {", ".join(f"{c} = excluded.{c}" for c in PRED_FIELDS)},
        updated_at = excluded.updated_at
    """
    conn.execute(sql, [*values.values(), now, now])


def fill_observed(conn: sqlite3.Connection, city: str, observed: dict) -> int:
    """Write the observed Tmax for each target date in ``observed`` ({'YYYY-MM-DD': tmax}).

    observed_alert = observed_tmax_c >= alert_threshold_c of that prediction row.
    Returns the number of rows updated.
    """
    n = 0
    now = _now()
    for target_date, tmax in observed.items():
        cur = conn.execute(
            """
            UPDATE predictions
               SET observed_tmax_c = ?,
                   observed_alert = CASE WHEN alert_threshold_c IS NULL THEN NULL
                                         ELSE (? >= alert_threshold_c) END,
                   updated_at = ?
             WHERE city = ? AND target_date = ?
               AND (observed_tmax_c IS NULL OR observed_tmax_c != ?)
            """,
            (float(tmax), float(tmax), now, city, str(target_date), float(tmax)),
        )
        n += cur.rowcount
    return n


def read_predictions(path: str | Path, city: str | None = None) -> pd.DataFrame:
    """The whole table as a DataFrame (used by the dashboard and evaluation EV-09)."""
    with connect(path) as conn:
        q = "SELECT * FROM predictions" + (" WHERE city = ?" if city else "") + " ORDER BY target_date, run_date"
        df = pd.read_sql_query(q, conn, params=[city] if city else None)
    for c in ["run_date", "target_date", "as_of_date"]:
        df[c] = pd.to_datetime(df[c])
    return df
