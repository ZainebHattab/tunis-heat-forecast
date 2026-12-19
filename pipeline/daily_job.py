"""Daily job (DEP-02, owner: Chaima). Scheduled by .github/workflows/daily.yml.

Each run, shortly after local midnight in Tunis:

1. fetch the last days + the coming days from the Open-Meteo Forecast API (live source, D6);
2. predict Tmax and the heat alert for ``target_date = run_date`` using the day that just
   ended (``as_of_date = run_date - 1``), with the same code as the API (src/serving.py);
3. store the prediction **and Open-Meteo's own forecast** for the same target date (EV-09);
4. fill ``observed_tmax_c`` / ``observed_alert`` for past target dates that are now complete.

    python -m pipeline.daily_job --city tunis --store store/predictions.sqlite

Any error makes the process exit non-zero, so a failed run shows up red in GitHub Actions.
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta

import pandas as pd

from pipeline.store import connect, fill_observed, upsert_prediction
from src.data.fetch import fetch_forecast, today_local
from src.serving import DataUnavailable, load_models, make_prediction

log = logging.getLogger("daily_job")

PAST_DAYS = 40  # history for features (lags up to 7 days, rolling windows) + backfill of observed


def run(
    city: str = "tunis",
    store_path: str = "store/predictions.sqlite",
    run_date: date | None = None,
    fetch=fetch_forecast,
    model=None,
) -> dict:
    run_date = run_date or today_local()
    as_of = run_date - timedelta(days=1)
    target = run_date
    model = model or load_models()

    daily = fetch(city, past_days=PAST_DAYS, forecast_days=2)
    daily["date"] = pd.to_datetime(daily["date"])
    complete = daily[daily["n_hours"] == 24]

    history = complete[complete["date"] <= pd.Timestamp(as_of)].reset_index(drop=True)
    if history.empty or history["date"].max() != pd.Timestamp(as_of):
        raise DataUnavailable(f"as_of_date {as_of} is missing or incomplete in the forecast-API data")

    pred = make_prediction(city, as_of, history, model)

    om = complete.loc[complete["date"] == pd.Timestamp(target), "tmax"]
    om_tmax = float(om.iloc[0]) if not om.empty else None

    row = {
        "run_date": run_date.isoformat(),
        "city": city,
        "target_date": target.isoformat(),
        "as_of_date": as_of.isoformat(),
        "pred_tmax_c": pred["tmax_pred_c"],
        "pred_alert_prob": pred["heat_alert_prob"],
        "pred_alert": pred["heat_alert"],
        "alert_threshold_c": pred["alert_threshold_c"],
        "model_version": pred["model_version"],
        "openmeteo_forecast_tmax_c": om_tmax,
        "input_source": "forecast",
    }
    # Observed Tmax for every complete past day we have (backfills missed runs too)
    observed = {d.date().isoformat(): t for d, t in zip(history["date"], history["tmax"])}

    with connect(store_path) as conn:
        upsert_prediction(conn, row)
        n_obs = fill_observed(conn, city, observed)

    summary = {**row, "observed_rows_updated": n_obs}
    log.info("Stored prediction %s", summary)
    return summary


def _main():
    p = argparse.ArgumentParser(description="Daily prediction job")
    p.add_argument("--city", default="tunis")
    p.add_argument("--store", default="store/predictions.sqlite")
    p.add_argument("--run-date", type=date.fromisoformat, default=None, help="YYYY-MM-DD (default: today in Tunis)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = run(args.city, args.store, args.run_date)
    print(
        f"{s['city']} {s['target_date']}: predicted Tmax {s['pred_tmax_c']} °C "
        f"(Open-Meteo {s['openmeteo_forecast_tmax_c']} °C), alert={bool(s['pred_alert'])}, "
        f"model {s['model_version']}, observed rows updated: {s['observed_rows_updated']}"
    )


if __name__ == "__main__":
    _main()
