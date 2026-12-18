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
> Filled in progressively as the project advances.
- Pull data: `notebooks/01_pull_data.ipynb` (later: `python -m src.fetch_data`)
- Train: `python -m src.train_a` / `python -m src.train_b` *(TBD)*
- MLflow UI: `mlflow ui` then open http://127.0.0.1:5000
- API: `docker compose up` then open http://localhost:8000/docs *(TBD)*
- Dashboard: `streamlit run app/dashboard.py` *(TBD)*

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