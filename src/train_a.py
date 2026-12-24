"""Target A: next-day Tmax, evaluated on the walk-forward folds (MD-04).

    python -m src.train_a               # reads data/tunis_daily.parquet, logs to MLflow
    python -m src.train_a --no-mlflow

Models predict the anomaly of day d+1; metrics are computed on raw Tmax in °C. The
climatology and the alert threshold are refit on the training rows of every fold.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.climatology import fit_climatology
from src.features import make_features
from src.splits import walk_forward_splits
from src.threshold import compute_threshold

RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 30.0, 100.0, 300.0]
VALIDATION_DAYS = 365


class LastYearSplit:
    """One split in time order: the last ``VALIDATION_DAYS`` rows are the validation block."""

    def split(self, X, y=None, groups=None):
        rows = np.arange(len(X))
        yield rows[:-VALIDATION_DAYS], rows[-VALIDATION_DAYS:]

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return 1


def ridge() -> GridSearchCV:
    """Ridge with alpha chosen on the last year of the training rows, then refit on all."""
    return GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": RIDGE_ALPHAS},
        cv=LastYearSplit(),
        scoring="neg_mean_absolute_error",
    )


# name -> factory returning an unfitted scikit-learn regressor
MODELS: dict[str, Callable] = {"ridge": ridge}

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def next_day_tmax(dates: pd.Series, source: pd.DataFrame) -> np.ndarray:
    """Tmax of the day after each date, looked up in ``source`` (NaN if it is not there)."""
    lookup = source.set_index("date")["tmax"]
    return (dates + pd.Timedelta(days=1)).map(lookup).to_numpy(dtype=float)


def predict_fold(df: pd.DataFrame, train_pos, test_pos, models: dict) -> pd.DataFrame:
    """Predictions of the baselines and models on one test fold, one row per (day, model)."""
    train = df.iloc[train_pos]
    clim = fit_climatology(train)
    threshold = compute_threshold(train)
    X = make_features(df, clim)

    # Training targets come from the training rows only, so the last row has none
    y_train = next_day_tmax(train["date"], train)
    y_test = next_day_tmax(df["date"].iloc[test_pos], df)
    target_dates = df["date"] + pd.Timedelta(days=1)
    normal_next = clim.predict(target_dates)

    complete = X.notna().all(axis=1).to_numpy()
    fit_ok = complete[train_pos] & ~np.isnan(y_train)
    test_ok = complete[test_pos] & ~np.isnan(y_test)
    fit_pos, eval_pos = train_pos[fit_ok], test_pos[test_ok]

    preds = {
        "persistence": df["tmax"].to_numpy()[eval_pos],
        "climatology": normal_next[eval_pos],
    }
    anomaly = y_train[fit_ok] - normal_next[fit_pos]
    params = {}
    for name, factory in models.items():
        model = factory().fit(X.iloc[fit_pos], anomaly)
        preds[name] = normal_next[eval_pos] + model.predict(X.iloc[eval_pos])
        params[name] = str(getattr(model, "best_params_", ""))

    y_true = y_test[test_ok]
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "date": target_dates.iloc[eval_pos].to_numpy(),
                    "model": name,
                    "y_true": y_true,
                    "y_pred": pred,
                    "alert": y_true >= threshold,
                    "params": params.get(name, ""),
                }
            )
            for name, pred in preds.items()
        ],
        ignore_index=True,
    )


def metrics(rows: pd.DataFrame) -> dict:
    error = rows["y_pred"] - rows["y_true"]
    alert = rows["alert"].to_numpy()
    return {
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "mae_alert": float(error[alert].abs().mean()) if alert.any() else np.nan,
        "bias": float(error.mean()),
        "days": len(rows),
        "alert_days": int(alert.sum()),
    }


def evaluate(daily_df: pd.DataFrame, models: dict | None = None, splits=None):
    """Return (predictions, per-fold metrics, average over folds, metrics by season)."""
    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    models = MODELS if models is None else models
    splits = walk_forward_splits(df) if splits is None else splits

    preds = pd.concat(
        [predict_fold(df, tr, te, models).assign(fold=k) for k, (tr, te) in enumerate(splits, 1)],
        ignore_index=True,
    )
    by_fold = pd.DataFrame(
        [
            {"model": m, "fold": k, **metrics(g), "params": g["params"].iloc[0]}
            for (m, k), g in preds.groupby(["model", "fold"])
        ]
    )
    table = by_fold.groupby("model")[["mae", "rmse", "mae_alert", "bias"]].mean().sort_values("mae")
    by_season = pd.DataFrame(
        [
            {"model": m, "season": s, **metrics(g)}
            for (m, s), g in preds.groupby(["model", preds["date"].dt.month.map(SEASONS)])
        ]
    )
    return preds, by_fold, table, by_season


def log_mlflow(by_fold: pd.DataFrame) -> None:
    import mlflow

    mlflow.set_experiment("target_A")
    for name, rows in by_fold.groupby("model"):
        with mlflow.start_run(run_name=name):
            for r in rows.itertuples():
                if r.params:
                    mlflow.log_param(f"fold{r.fold}", r.params)
            for r in rows.itertuples():
                for metric in ("mae", "rmse", "mae_alert", "bias"):
                    value = getattr(r, metric)
                    if not np.isnan(value):
                        mlflow.log_metric(metric, value, step=r.fold)
            for metric in ("mae", "rmse", "mae_alert"):
                mlflow.log_metric(f"mean_{metric}", rows[metric].mean())


def _main() -> None:
    from src.data.fetch import load_daily

    p = argparse.ArgumentParser()
    p.add_argument("--city", default="tunis")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="reports")
    p.add_argument("--no-mlflow", action="store_true")
    args = p.parse_args()

    _, by_fold, table, by_season = evaluate(load_daily(args.city, args.data))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by_fold.round(3).to_csv(out / "metrics_A_by_fold.csv", index=False)
    table.round(3).to_csv(out / "table_A.csv")
    by_season.round(3).to_csv(out / "season_A.csv", index=False)
    if not args.no_mlflow:
        log_mlflow(by_fold)

    print(by_fold.round(3).to_string(index=False))
    print("\nAverage over folds:")
    print(table.round(3).to_string())
    print("\nBy season:")
    print(by_season.round(3).to_string(index=False))


if __name__ == "__main__":
    _main()
