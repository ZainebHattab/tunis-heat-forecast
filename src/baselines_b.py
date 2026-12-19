"""Target B baselines (MD-03, owner: Chaima).

* Persistence rule: alert tomorrow if today is an alert day.
* Climatology rule: score = frequency of alert days for tomorrow's day of year in the
  training years (circular ±7-day window). Binary decision: the score cut-off that maximizes
  F1 **on the training rows** of the fold.

Everything (threshold, climatology, cut-off) is fitted on the training rows of each fold.

    python -m src.baselines_b       # writes reports/baselines_b_by_fold.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.threshold import _as_positions, compute_threshold, get_splits, is_alert, make_target_b

WINDOW_DAYS = 7


def _doy(dates: pd.Series) -> np.ndarray:
    """Day of year on a 365-day calendar (29 Feb is merged with 28 Feb)."""
    d = pd.to_datetime(dates)
    doy = d.dt.dayofyear.to_numpy().copy()
    leap_from_feb29 = d.dt.is_leap_year.to_numpy() & (doy >= 60)
    doy[leap_from_feb29] -= 1
    return np.clip(doy, 1, 365)


def alert_climatology(train_df: pd.DataFrame, threshold: float, window: int = WINDOW_DAYS) -> np.ndarray:
    """Array of length 366 (index = day of year 1..365): share of alert days within ±window days."""
    doy = _doy(train_df["date"])
    alert = is_alert(train_df["tmax"].to_numpy(), threshold).astype(float)
    hits = np.bincount(doy, weights=alert, minlength=366)[1:]
    days = np.bincount(doy, minlength=366)[1:].astype(float)
    kernel = np.ones(2 * window + 1)
    pad = lambda a: np.concatenate([a[-window:], a, a[:window]])  # noqa: E731 circular year
    h = np.convolve(pad(hits), kernel, mode="valid")
    n = np.convolve(pad(days), kernel, mode="valid")
    freq = np.divide(h, n, out=np.zeros_like(h), where=n > 0)
    return np.concatenate([[np.nan], freq])


def _best_f1_cutoff(y: np.ndarray, score: np.ndarray) -> float:
    best_cut, best_f1 = 0.5, -1.0
    for cut in np.unique(score):
        f1 = f1_score(y, score >= cut, zero_division=0)
        if f1 > best_f1:
            best_cut, best_f1 = float(cut), f1
    return best_cut


def classification_metrics(y_true, y_pred, score) -> dict:
    y_true = np.asarray(y_true).astype(int)
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, score) if y_true.sum() > 0 else np.nan,
        "alert_days": int(y_true.sum()),
        "positive_rate": float(y_true.mean()),
    }


def evaluate_baselines(daily_df: pd.DataFrame, splits: Iterable) -> pd.DataFrame:
    """Per-fold metrics of both baseline rules. One row per (fold, model)."""
    df = daily_df.sort_values("date").reset_index(drop=True)
    rows = []
    for k, (tr, te) in enumerate(splits, start=1):
        tr, te = _as_positions(tr, len(df)), _as_positions(te, len(df))
        train, test = df.iloc[tr], df.iloc[te]
        thr = compute_threshold(train)

        # Labels: training rows whose tomorrow falls in the test block are dropped (no leakage)
        y_train = make_target_b(train, thr)
        y_test = make_target_b(df, thr).iloc[te]  # last test row has no tomorrow -> NaN
        tr_ok, te_ok = y_train.notna().to_numpy(), y_test.notna().to_numpy()

        clim = alert_climatology(train, thr)
        tomorrow = lambda d: pd.to_datetime(d["date"]) + pd.Timedelta(days=1)  # noqa: E731

        # Persistence
        pers_score = is_alert(test["tmax"].to_numpy(), thr).astype(float)
        m = classification_metrics(y_test[te_ok], pers_score[te_ok] >= 0.5, pers_score[te_ok])
        rows.append({"fold": k, "model": "persistence", "threshold_c": round(thr, 2), "cutoff": 0.5, **m})

        # Climatology
        clim_train = clim[_doy(tomorrow(train))]
        clim_test = clim[_doy(tomorrow(test))]
        cut = _best_f1_cutoff(y_train[tr_ok].to_numpy(), clim_train[tr_ok])
        m = classification_metrics(y_test[te_ok], clim_test[te_ok] >= cut, clim_test[te_ok])
        rows.append({"fold": k, "model": "climatology", "threshold_c": round(thr, 2), "cutoff": round(cut, 4), **m})

    out = pd.DataFrame(rows)
    num = ["precision", "recall", "f1", "pr_auc", "positive_rate"]
    out[num] = out[num].round(4)
    return out


def summary_table(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Average over folds, in the layout of Models & Metrics table B."""
    g = per_fold.groupby("model", sort=False)
    return pd.DataFrame(
        {
            "precision": g["precision"].mean(),
            "recall": g["recall"].mean(),
            "f1": g["f1"].mean(),
            "pr_auc": g["pr_auc"].mean(),
            "alert_days_in_test": g["alert_days"].sum(),
            "no_skill_pr_auc": g["positive_rate"].mean(),
        }
    ).round(3)


def _main():
    from src.data.fetch import load_daily

    p = argparse.ArgumentParser()
    p.add_argument("--city", default="tunis")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="reports/baselines_b_by_fold.csv")
    args = p.parse_args()
    df = load_daily(args.city, args.data)
    per_fold = evaluate_baselines(df, get_splits(df))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(args.out, index=False)
    print(per_fold.to_string(index=False))
    print("\nAverage over folds (copy into Models & Metrics, table B):")
    print(summary_table(per_fold).to_string())


if __name__ == "__main__":
    _main()
