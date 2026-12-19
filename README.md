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
Both use `walk_forward_splits()` from `src/splits.py` (DP-04) when it exists, else a provisional version (with a warning).

### 4. Train
- `python -m src.train_a` / `python -m src.train_b` *(TBD, MD-04 to MD-08)*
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

Until DEP-05, the API serves a **dummy persistence model** (tomorrow = today, `climatology_c` is `null`, alert threshold is a placeholder of 35 °C, set with `DUMMY_ALERT_THRESHOLD_C`).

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
- `main` is protected: no direct pushes; every change goes through a PR with **the other person's approval**.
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