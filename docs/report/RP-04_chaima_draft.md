# Report draft: Target B, API, daily job, deployment (RP-04, Chaima)

> Draft written before the final numbers. Every `[[...]]` is a value to copy from the file named
> inside it after the real run (Models & Metrics sheet, `reports/`, MLflow). Do not fill them
> from runs made with `features_provisional` or `provisional_splits`.

---

## 4. Target B: forecasting heat-alert days

### 4.1 Definition

A day is a **heat-alert day** when its maximum temperature (local calendar day, Africa/Tunis)
reaches the 95th percentile of daily Tmax in the training years. The model, run at the end of
day *d*, gives the probability that day *d+1* is an alert day. The threshold is recomputed in
every walk-forward fold from the training rows only, so the test years never influence it; for
the final model it is **[[models/model_B_meta.json: alert_threshold_c]] °C**. The same threshold
marks the alert days on which Target A reports its MAE on alert days.

By construction about 5% of days are alerts (roughly 18 a year, nearly all from June to
September), and they come in runs during heat waves. Two consequences shape the whole chapter:
accuracy is useless (always answering "no alert" is right about 95% of the time), and one test
year holds only a handful of independent events, so results vary from fold to fold.

### 4.2 What we optimize

A missed alert is worse than a false alarm: it leaves people and services unprepared for a very
hot day, while a false alarm costs a precaution taken for nothing. Too many false alarms still
erode trust. We therefore choose the decision cut-off that gives the **highest recall while
keeping precision at 0.50 or more** (at most one false alarm per correct alert). We report
precision, recall and F1 at that cut-off, and **PR-AUC** as the main score that does not depend on
the cut-off. A model has skill only if its PR-AUC beats the share of alert days (the no-skill
level, [[table_B.csv: no_skill_pr_auc]]).

### 4.3 Method

- **Baselines.** *Persistence*: alert tomorrow if today is an alert day. *Climatology*: the
  share of alert days around tomorrow's date in the training years, with the cut-off that
  maximizes F1 on the training rows.
- **Models.** Logistic regression with L2 penalty (standardized features; C in {0.1, 1, 10}),
  random forest (300 trees, minimum leaf size 3 or 10), and LightGBM (decision D5; early
  stopping). Each was tried with and without class weights (`class_weight="balanced"`,
  `scale_pos_weight` for LightGBM). Test folds are never resampled.
- **Features.** The shared feature set of `src/features.py` (Section 3): lags of Tmax (1, 2, 3
  and 7 days), 3- and 7-day rolling means, humidity, wind, pressure and its daily change, cloud
  cover, precipitation and the day of year as sine/cosine.
- **Validation.** Expanding-window walk-forward with 1-year test blocks ([[reports/ fold table:
  number of folds]] folds, decision D4). Inside each fold, the last 365 days of the training rows
  are a validation block: hyperparameters, class weights, LightGBM early stopping and the
  decision cut-off are all chosen there. The test year is only used for the final scores.
- **Tracking.** Every run is logged to MLflow (experiment `target_B`, run
  [[models/model_B_meta.json: mlflow_run_id]]).

### 4.4 Results

**Table B.** Test folds, mean over folds.

| Model | Precision | Recall | F1 | PR-AUC (± sd) | Alert days in test |
|---|---|---|---|---|---|
| Persistence | [[table_B.csv]] | | | | |
| Climatology | | | | | |
| Logistic regression | | | | | |
| Random forest | | | | | |
| LightGBM | | | | | |
| No skill | | | | [[no_skill_pr_auc]] | |

*To write after the run (3 to 5 sentences):* best model vs best baseline on PR-AUC and F1; whether
the 0.50 precision target was reached on the test folds; how many alert days each fold had and
how much the scores move between folds (Figure `confusion_B.png`); what the reliability curve
shows about the probabilities (`reliability_B.png`).

**Decision cut-off.** [[model_B_meta.json: decision_cutoff]], chosen by
[[model_B_meta.json: cutoff_rule]] on the pooled validation predictions.

**Feature importance** (`feature_importance_B.png`, permutation importance, drop in PR-AUC on the
last fold's validation block). *To write:* the 3 most important features, and how this compares
with Target A.

Figures: `pr_curves_B.png`, `confusion_B.png`, `reliability_B.png`, `feature_importance_B.png`.

---

## 6. Deployment

### 6.1 Architecture

```mermaid
flowchart LR
    OM[(Open-Meteo<br/>archive API)] -->|fetch_data| D[data/tunis_daily.parquet]
    D --> F[src/features.py]
    F --> T[Training<br/>train_a / train_b<br/>MLflow]
    T --> M[models/<br/>model_A, model_B<br/>+ metadata]
    OMF[(Open-Meteo<br/>forecast API)] -->|fetch_forecast| API[FastAPI in Docker<br/>/health /predict]
    M --> API
    F --> API
    OMF --> J[Daily job<br/>GitHub Actions 00:30]
    M --> J
    F --> J
    J -->|predictions + observed| S[(SQLite live store<br/>data branch)]
    S --> DB[Streamlit dashboard]
    API --> R[Render free tier<br/>public URL]
```

The same module, `src/serving.py`, produces the prediction for the API and the daily job, and
both build features with `src/features.py`: there is no copied feature code, so the deployed
model sees exactly the features it was trained on.

### 6.2 API

The service is a FastAPI application packaged in a Docker image (Python 3.12-slim).

- `GET /health` returns the status and the version of the models in use.
- `POST /predict` takes a city and an optional `as_of_date` (default: the latest complete day)
  and returns the forecast for the next day: predicted Tmax, the climatology for that date, the
  heat-alert probability, the yes/no alert at the stored cut-off, the threshold in °C, the model
  version and the generation time (UTC).
- Invalid input (unknown city, malformed date, a date before 2017 or not yet complete) returns
  HTTP 422; an unreachable data source returns 503 instead of a wrong answer.

Recent inputs come from Open-Meteo's forecast API (its `past_days` option), because the archive
used for training is only complete a few days later (decision D6). The difference between the
two sources was measured on the last 30 days: [[reports/source_gap.csv: mean_abs_diff tmax]] °C
on Tmax on average ([[verdict from DU-05]]).

### 6.3 Daily job and live store

A scheduled GitHub Actions workflow runs every day at 00:30 Tunis time. It fetches the last 40
days and the next two, predicts the day that is starting from the day that just ended, and stores
in a SQLite table: the prediction, **Open-Meteo's own forecast for the same day** (so our model
can be compared with a professional forecast, Section 5), and, once a day is over, the observed
Tmax and whether it was an alert day. Inserts are keyed on run date, city and target date, so
running the job twice on the same day does not create duplicates. The database is committed to a
separate `data` branch, so it persists between runs at no cost; a failed run turns red in the
Actions tab and GitHub notifies the repository owner. The job ran unattended from
[[first run date]] to [[last run date]] ([[n]] runs, [[n failed]] failures).

### 6.4 Hosting

The API runs on Render's free plan (decision D7) at [[public URL]]. The free plan has no expiry
and needs no card, but the service sleeps after 15 minutes without traffic and the first request
then takes about a minute. AWS was ruled out because its free tier expires and can bill; Hugging
Face Spaces now requires a paid plan for Docker applications. The dashboard is hosted on
Streamlit Community Cloud at [[dashboard URL]] and reads the live store from the `data` branch.

### 6.5 Reproducibility

Each saved model has a metadata file with its feature list, training window, alert threshold,
decision cut-off, library versions, MLflow run ID and the git commit of the feature code. The
metadata also stores one known prediction; reloading the model in a clean environment reproduces
it exactly (checked by `check_saved_model`). Tests run offline on mocked API responses and
synthetic data ([[n]] tests).
