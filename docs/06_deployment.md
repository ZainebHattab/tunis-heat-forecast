# 06 Deployment

## Architecture (FastAPI, Docker, GitHub Actions, Streamlit)

Diagram and description: `docs/report/RP-04_template.md` (rendered to `RP-04_chaima.md` by `python -m src.report_b`), section 6.1.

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

## Hosting (DEP-08, decision D7)

**Choice: Render free web service, Docker runtime** (`render.yaml` at the repo root).

Why: free plan with no expiry date and no card, builds our existing Dockerfile, gives an HTTPS URL.
Not AWS (free tier expires and can bill, as the Decisions sheet warns). Hugging Face Spaces:
its documentation now says Docker Spaces need a paid plan, so it is not an option for us.

Free-plan limits to state in the report and the demo:
- The service **spins down after 15 minutes without traffic**; the next request waits **about one
  minute** while it starts again. Open the URL a minute before the demo.
- 750 free instance hours per month per workspace (enough for one service).
- The filesystem is ephemeral: the API must not write anything it needs later. The live store
  lives on the `data` branch, not on Render.

Steps (one person, about 15 minutes):
1. Render -> sign up with GitHub -> **New -> Blueprint** -> pick the repo -> Apply.
2. Wait for the build, then check from a phone and from the terminal:
   `python -m api.check_live https://<service-name>.onrender.com`
3. Put the URL in the README and in the Decisions sheet (D7).

Models in the image: `models/*.pkl` is git-ignored, so Render builds an image **with the dummy
model** until the final models are committed on purpose
(`git add -f models/model_B.pkl models/model_B_meta.json`, same for model A; files are small).

## Monitoring and failure handling
## How to run and reproduce
