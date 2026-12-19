"""Train/serve gap: archive (training source) vs forecast API (live source). DU-05, owner: Chaima.

The model is trained on the archive (reanalysis) but the daily job reads recent days from the
Forecast API with ``past_days`` (the archive lags a few days). This module compares the two
sources on the same past days.

    python -m src.source_gap --days 30
"""

from __future__ import annotations

import argparse
from datetime import timedelta

import pandas as pd

GAP_VARIABLES = ["tmax", "tmin", "tmean", "humidity_mean", "wind_max", "pressure_mean", "cloud_mean", "precip_sum"]
UNITS = {"tmax": "°C", "tmin": "°C", "tmean": "°C", "humidity_mean": "%", "wind_max": "km/h",
         "pressure_mean": "hPa", "cloud_mean": "%", "precip_sum": "mm"}

# Rule of thumb for the verdict: the gap on tmax must stay well below the error we expect
# from the model (~1.5-2 °C MAE), otherwise the live inputs are a different distribution.
TMAX_GAP_OK_C = 0.5


def compare_sources(archive: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute difference, mean bias (forecast - archive) and correlation per variable,
    on the complete days (n_hours == 24) present in both sources."""
    a = archive[archive["n_hours"] == 24].set_index("date")
    f = forecast[forecast["n_hours"] == 24].set_index("date")
    common = a.index.intersection(f.index)
    if len(common) == 0:
        raise ValueError("No common complete days between archive and forecast data")
    rows = []
    for v in GAP_VARIABLES:
        diff = f.loc[common, v] - a.loc[common, v]
        rows.append({
            "variable": v,
            "unit": UNITS[v],
            "n_days": len(common),
            "mean_abs_diff": round(float(diff.abs().mean()), 3),
            "mean_bias": round(float(diff.mean()), 3),
            "max_abs_diff": round(float(diff.abs().max()), 3),
            "correlation": round(float(a.loc[common, v].corr(f.loc[common, v])), 3),
        })
    return pd.DataFrame(rows)


def verdict(gap: pd.DataFrame, tmax_ok: float = TMAX_GAP_OK_C) -> str:
    t = gap.set_index("variable").loc["tmax"]
    if t["mean_abs_diff"] <= tmax_ok:
        return (f"Acceptable: tmax differs by {t['mean_abs_diff']:.2f} °C on average "
                f"(bias {t['mean_bias']:+.2f} °C) over {int(t['n_days'])} days. Keep D6 option (a).")
    return (f"Needs a fix: tmax differs by {t['mean_abs_diff']:.2f} °C on average "
            f"(bias {t['mean_bias']:+.2f} °C). Options: subtract the bias in the daily job, "
            "or retrain on forecast-source data; record the choice in D6.")


def _main():
    from src.data.fetch import fetch_data, fetch_forecast, today_local

    p = argparse.ArgumentParser()
    p.add_argument("--city", default="tunis")
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--out", default="reports/source_gap.csv")
    args = p.parse_args()
    end = today_local() - timedelta(days=1)
    start = end - timedelta(days=args.days + 7)
    archive = fetch_data(args.city, start, end, save_dir=None)
    forecast = fetch_forecast(args.city, past_days=args.days + 7, forecast_days=1)
    forecast = forecast[forecast["date"] <= pd.Timestamp(end)]
    gap = compare_sources(archive, forecast)
    gap.to_csv(args.out, index=False)
    print(gap.to_string(index=False))
    print(verdict(gap))


if __name__ == "__main__":
    _main()
