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

## Dashboard hosting (DEP-09)

Streamlit Community Cloud (free, public repo, sign in with GitHub).

- The hosted app has no local store, so it reads `predictions.sqlite` from the `data` branch:
  `from dashboard.live_store import load_predictions` (falls back to the local
  `store/predictions.sqlite` when it exists). Wrap it in `st.cache_data(ttl=3600)`.
  `rolling_errors()` gives our daily error and Open-Meteo's, with rolling means.
- Steps once `dashboard/app.py` exists (DEP-06): share.streamlit.io -> Create app -> repo
  `ZainebHattab/tunis-heat-forecast`, branch `main`, file `dashboard/app.py` -> Deploy.
  Python 3.12; it installs `requirements.txt`.
- Free apps sleep after a few days without visits; open the URL before the demo.

## Model files expected by the API (DEP-05 / MD-10)

`src/serving.py` loads each target when its files exist in `models/`; otherwise that target
stays on the dummy persistence model. `GET /health` shows which versions are served.

| Target | Files | Notes |
|---|---|---|
| A | `model_A.pkl`, `model_A_meta.json`, climatology file | The model predicts the **anomaly** of Tmax(d+1) from `make_features(df, climatology)` (with `tmax_anom_lag1`), as in `src/train_a.py`. Forecast = climatology(d+1) + anomaly. `climatology_path` in the metadata points to the file; `save_climatology(clim, "models/climatology_A.json")` writes it in the expected format (`.csv` with 365 values or a `.pkl` of the `Climatology` object also work). Set `model_version`, e.g. `"A:ridge"`. |
| B | `model_B.pkl`, `model_B_meta.json` | Written by `python -m src.train_b`. |

Tested in `tests/test_serving_model_a.py`: a Ridge model A built like `train_a.py` gives the
same `/predict` value as computing it by hand for a known day, and the daily job stores its version.
