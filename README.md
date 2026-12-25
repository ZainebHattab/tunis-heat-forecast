# Tunis Weather Forecasting & Heat-Alert System

Next-day maximum temperature forecast (regression) and heat-alert detection (classification) for **Tunis**, built with CRISP-DM and a reproducible MLOps pipeline. Tozeur and Sfax are stretch goals only.

> **Honest scope:** a small model will not beat professional weather models. The goal is a clean, reproducible pipeline that **beats two baselines** (persistence and climatology).

> **Data caveat:** data comes from the Open-Meteo Historical Weather API, which is **model-based reanalysis, not weather-station observations**. All results must be read with this in mind.

## Targets
| | Task | Owner | Metrics |
|---|---|---|---|
| A | Regression: tomorrow's Tmax (modeled as anomaly vs day-of-year climatology) | Zaineb | MAE, RMSE on raw Tmax (°C); MAE on alert days |
| B | Classification: heat-alert day (tomorrow's Tmax > per-city 95th percentile of training data) | Chaima | Precision, Recall, F1, PR-AUC |

Models: Ridge / Logistic Regression (L2), Random Forest, one boosting library (XGBoost or LightGBM). Baselines: persistence, climatology.

## Structure
```
├── docs/            # one .md per CRISP-DM phase (01..06)
├── src/             # source code (features.py = single source of features)
├── api/             # FastAPI service (Dockerfile at the root)
├── pipeline/        # daily job + live store
├── render.yaml      # hosting on Render (free plan)
├── tests/           # pytest tests
├── notebooks/       # exploration (e.g. 01_pull_data.ipynb)
├── reports/         # figures, final report
├── data/            # git-ignored, local only
├── models/          # git-ignored (*.pkl)
├── requirements.txt
└── .github/         # PR template, CI workflows
```

## Setup
```bash
git clone https://github.com/YOUR_USER/tunis-heat-forecast.git
cd tunis-heat-forecast
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## How to run
> Filled in progressively as the project advances. Commands run from the repo root.

### Everything on real data in one command (Chaima's part)
```bash
python -m src.run_chaima            # add --refresh to download the data again
```
Runs, in order: data pull, EDA (+ `reports/eda_findings_draft.md`), archive vs forecast gap, thresholds
per fold, Target B baselines, Target B models (with the held-out 2026 check), the report sections
(`docs/report/RP-04_chaima.md`, numbers filled from `reports/`), `pytest`, then the EV-05 review of Target A
(`reports/ev05_reproduction.md`: committed vs reproduced numbers, automated leakage checks, issues to open).

### 1. Data (DU-01, DU-03)
```bash
python -m src.data.fetch --city tunis --start 2017-01-01     # -> data/tunis_hourly.parquet, data/tunis_daily.parquet
```
Or open `notebooks/01_pull_data.ipynb` (same function, plus contract checks).
`fetch_data(city, start, end)` in `src/data/fetch.py` retries with backoff and returns the daily schema of the Contracts sheet.

### 2. Exploration and data checks (DU-04, DU-05)
```bash
python -m src.eda                   # figures in reports/figures/, reports/data_quality.csv, reports/eda_summary.json
python -m src.source_gap --days 30  # archive vs forecast API, reports/source_gap.csv + verdict for D6
```

### 3. Target B threshold and baselines (DP-05, MD-03)
```bash
python -m src.threshold             # reports/thresholds_by_fold.csv (95th percentile of training Tmax, per fold)
python -m src.baselines_b           # reports/baselines_b_by_fold.csv + table B averages
```
Both use `walk_forward_splits()` from `src/splits.py` (DP-04): test years 2023 to 2025, 2026 kept aside for a final check.

### 4. Train
- Target A: `python -m src.train_a` (baselines; models to come). Outputs: `reports/table_A.csv`,
  `reports/metrics_A_by_fold.csv`, `reports/season_A.csv`.
- Target B (MD-07 to MD-11, EV-02, EV-04):
  ```bash
  python -m src.train_b          # or notebooks/04_target_B.ipynb
  ```
  Trains logistic regression, random forest and LightGBM in walk-forward folds, picks the model and
  the alert cut-off on validation blocks, evaluates on the test folds next to the baselines, and saves
  `models/model_B.pkl` + `models/model_B_meta.json`. Outputs: `reports/table_B.csv`,
  `reports/metrics_B_by_fold.csv`, `reports/model_selection_B.csv`, `reports/holdout_B.csv` (final check on
  2026, refit on 2017-2025), figures `*_B.png`. MLflow: experiment `target_B`, one run per model (same
  convention as `target_A`). Report numbers: `python -m src.report_b`.
  Features come from `src/features.py` and folds from `src/splits.py`.
- MLflow UI: `mlflow ui` then open http://127.0.0.1:5000

### 5. API (DEP-01)
```bash
docker build -t tunis-heat-api .
docker run -p 8000:8000 tunis-heat-api
# or without Docker: uvicorn api.main:app --reload
```
Open http://localhost:8000/docs. Endpoints:
- `GET /health` -> `{"status": "ok", "model_version": "..."}`
- `POST /predict` with `{"city": "tunis", "as_of_date": "2026-07-15"}` (`as_of_date` optional, default = yesterday) -> forecast for `as_of_date + 1`.
- Errors: `422` invalid city or date, `503` Open-Meteo unreachable.

Model loading (`src/serving.py`): when `models/model_B.pkl` and its metadata exist, the heat alert comes from model B (threshold and cut-off from its metadata). Target A stays a **dummy persistence model** (tomorrow = today, `climatology_c` is `null`) until model A is saved. With no model files at all, the alert part is dummy too (placeholder threshold 35 °C, `DUMMY_ALERT_THRESHOLD_C`). `GET /health` shows which versions are served.

#### Public URL (DEP-08)
Hosted on Render's free plan with `render.yaml` (steps in `docs/06_deployment.md`). URL: *(to add)*.
Check it: `python -m api.check_live https://<service>.onrender.com`.
Free-plan limit: the service sleeps after 15 minutes without traffic and the first request takes about a minute.

### 6. Daily job (DEP-02)
```bash
python -m pipeline.daily_job --city tunis --store store/predictions.sqlite
```
`.github/workflows/daily.yml` runs it every day at 00:30 Tunis time (and on demand from the Actions tab). Each run predicts today's Tmax from yesterday, stores Open-Meteo's own forecast for the same day, and fills the observed Tmax of past days. The SQLite store is committed to the `data` branch. Scheduled workflows only run on the default branch of the main repo.

### 7. Dashboard
- `streamlit run dashboard/app.py` *(TBD, DEP-06)*

### Tests
```bash
pytest          # all tests are offline (mocked API, synthetic data)
```
`src/data/synthetic.py` generates **synthetic** Tunis-like data for tests only: never report numbers computed on it.

## Rules of the project
- **Time-based splits only. Never shuffle.**
- Threshold, climatology and scaling are computed on **training data only**.
- `src/features.py` is the **single source of features** (training, API and daily job all import it).
- Each of us writes tests for the other's code.

## Git workflow
- Every change goes through a PR (no direct pushes to `main`, by agreement). The other person reviews and merges; if they are unavailable for 24 hours, the author may self-merge once tests pass and note it in the PR and the Sync log.
- Branches: `feature/data`, `feature/target-a`, `feature/target-b`, `feature/api`, `feature/pipeline`.
- **One PR per task.** PR title starts with the task ID: `DP-02: features.py`.
- The reviewer merges (squash merge). Delete the branch after merge.

## Commit message convention
Format: `<type>(<TASK-ID>): <short imperative summary>`

Types: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `ci`, `data`.

Examples:
```
feat(DP-02): add lag and rolling features to features.py
test(DP-02): add leakage test for climatology
docs(BU-03): define Target A
```
Keep the summary under 72 characters, in English, no trailing period.

## Team
Zaineb (repo, data, features, Target A, MLflow, dashboard) · Chaima (Target B, API, daily job, hosting)