"""Heat-alert threshold and Target B labels (DP-05, owner: Chaima).

Decision D3, proposed default (a): the alert threshold is the 95th percentile of daily Tmax
in the **training rows of the current fold**. It is recomputed inside every fold and never
sees validation or test rows.

    python -m src.threshold          # writes reports/thresholds_by_fold.csv

Label convention (docs/01_business_understanding.md): the row of day d carries the label of
day d+1, ``alert(d+1) = Tmax(d+1) >= threshold``.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

DEFAULT_QUANTILE = 0.95  # D3 option (a); 0.90 is option (c)
MIN_ALERT_DAYS = 15  # minimum alert days per test fold before we switch to (c) or pool folds


def compute_threshold(train_df: pd.DataFrame, quantile: float = DEFAULT_QUANTILE, column: str = "tmax") -> float:
    """Alert threshold in °C: the ``quantile`` of ``column`` over the training rows only.

    Pass only the training rows of a fold. Missing values are ignored.
    """
    values = pd.to_numeric(train_df[column], errors="coerce").dropna()
    if values.empty:
        raise ValueError("compute_threshold() got no valid training values")
    if not 0.5 < quantile < 1:
        raise ValueError(f"quantile must be between 0.5 and 1, got {quantile}")
    return float(np.quantile(values.to_numpy(), quantile))


def is_alert(tmax: pd.Series | float, threshold: float):
    """Alert day if Tmax >= threshold (same rule as ``observed_alert`` in the live store)."""
    return tmax >= threshold


def make_target_b(daily_df: pd.DataFrame, threshold: float) -> pd.Series:
    """Target B for each row d: 1.0 if day d+1 is an alert day, 0.0 if not, NaN if unknown.

    Rows are matched by calendar date (not by position) so a gap in the data gives NaN
    instead of silently pairing day d with a later day.
    """
    df = daily_df[["date", "tmax"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    nxt = df.set_index("date")["tmax"]
    tomorrow_tmax = (df["date"] + pd.Timedelta(days=1)).map(nxt)
    y = (tomorrow_tmax >= threshold).astype(float)
    y[tomorrow_tmax.isna()] = np.nan
    y.index = daily_df.index
    y.name = "alert_tomorrow"
    return y


def _as_positions(idx, n: int) -> np.ndarray:
    idx = np.asarray(idx)
    if idx.dtype == bool:
        if len(idx) != n:
            raise ValueError("boolean mask length differs from the data")
        return np.flatnonzero(idx)
    return idx.astype(int)


def provisional_splits(daily_df: pd.DataFrame, n_test_years: int = 3, min_train_years: int = 3):
    """TEMPORARY stand-in for Zaineb's ``walk_forward_splits()`` (DP-04).

    Expanding window, 1-year test blocks on the last ``n_test_years`` complete years.
    Delete this once src/splits.py is merged; everything here accepts any iterable of
    (train_positions, test_positions).
    """
    dates = pd.to_datetime(daily_df["date"]).reset_index(drop=True)
    counts = dates.dt.year.value_counts()
    years = sorted(y for y, c in counts.items() if c >= 360)
    test_years = years[min_train_years:][-n_test_years:]
    for y in test_years:
        train = np.flatnonzero(dates.dt.year < y)
        test = np.flatnonzero(dates.dt.year == y)
        yield train, test


def get_splits(daily_df: pd.DataFrame) -> Iterable:
    """Use Zaineb's walk_forward_splits() when it exists, else the provisional version."""
    try:
        from src.splits import walk_forward_splits  # DP-04
    except ImportError:
        warnings.warn("src/splits.py (DP-04) not merged yet: using provisional_splits()", stacklevel=2)
        return list(provisional_splits(daily_df))
    return list(walk_forward_splits(daily_df))


def threshold_report(
    daily_df: pd.DataFrame,
    splits: Iterable,
    quantile: float = DEFAULT_QUANTILE,
    min_alert_days: int = MIN_ALERT_DAYS,
) -> pd.DataFrame:
    """One row per fold: dates, threshold (°C, training rows only), alert days in the test fold."""
    df = daily_df.reset_index(drop=True)
    rows = []
    for k, (tr, te) in enumerate(splits, start=1):
        tr, te = _as_positions(tr, len(df)), _as_positions(te, len(df))
        train, test = df.iloc[tr], df.iloc[te]
        thr = compute_threshold(train, quantile)
        n_alert = int(is_alert(test["tmax"], thr).sum())
        rows.append(
            {
                "fold": k,
                "train_start": train["date"].min().date(),
                "train_end": train["date"].max().date(),
                "test_start": test["date"].min().date(),
                "test_end": test["date"].max().date(),
                "train_rows": len(train),
                "test_rows": len(test),
                "quantile": quantile,
                "threshold_c": round(thr, 2),
                "alert_days_train": int(is_alert(train["tmax"], thr).sum()),
                "alert_days_test": n_alert,
                "alert_rate_test": round(n_alert / max(len(test), 1), 4),
                "enough_alert_days": n_alert >= min_alert_days,
            }
        )
    return pd.DataFrame(rows)


def _main():
    from src.data.fetch import load_daily

    p = argparse.ArgumentParser()
    p.add_argument("--city", default="tunis")
    p.add_argument("--data", default="data")
    p.add_argument("--quantile", type=float, default=DEFAULT_QUANTILE)
    p.add_argument("--out", default="reports/thresholds_by_fold.csv")
    args = p.parse_args()
    df = load_daily(args.city, args.data)
    rep = threshold_report(df, get_splits(df), args.quantile)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(args.out, index=False)
    print(rep.to_string(index=False))
    if not rep["enough_alert_days"].all():
        print(f"\nSome test folds have fewer than {MIN_ALERT_DAYS} alert days: "
              "raise it in the Decisions sheet (D3: use 0.90 or pool folds).")


if __name__ == "__main__":
    _main()
