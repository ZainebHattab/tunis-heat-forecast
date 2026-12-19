# 06 Deployment

## Architecture (FastAPI, Docker, GitHub Actions, Streamlit)
## Daily job

`pipeline/daily_job.py`, scheduled by `.github/workflows/daily.yml` at 23:30 UTC (00:30 in Tunis).

| Step | Detail |
|---|---|
| Fetch | Open-Meteo Forecast API, `past_days=40`, `forecast_days=2`, aggregated to the daily schema (`source = forecast`) |
| Predict | `as_of_date` = the day that just ended, `target_date` = today; same code as the API (`src/serving.py`) |
| Store | Upsert into `predictions` (key `run_date, city, target_date`), with Open-Meteo's own forecast Tmax for the target date |
| Observe | Fill `observed_tmax_c` and `observed_alert` for all past target dates that are now complete |
| Persist | `store/predictions.sqlite` committed to the `data` branch (D10) |
| Failure | Any error exits non-zero: the run turns red in the Actions tab and GitHub emails the repo owner |

Note: "observed" Tmax for recent days comes from the forecast API's past days (the archive lags), so it is the live source's best estimate, not the reanalysis value used in training (see DU-05).

## Hosting (free tier)
## Monitoring and failure handling
## How to run and reproduce