# 01 Business Understanding

## Objective
## Stakeholders and users
## Success criteria
### Target A: next-day maximum temperature (regression)

**Prediction target.** For a forecast issued at the end of local day *d*, the target is
`Tmax(d+1)`: the maximum of the hourly `temperature_2m` values over the **local calendar
day d+1** (timezone `Africa/Tunis`), for Tunis.

**Modeling form (anomaly).** The model predicts an anomaly relative to day-of-year climatology:

    anomaly(d+1) = Tmax(d+1) − clim(doy(d+1))
    Tmax_hat(d+1) = clim(doy(d+1)) + anomaly_hat(d+1)

**Climatology.** `clim(doy)` is the mean Tmax per day of the year, smoothed (e.g. circular
rolling window or low-order harmonics), and **computed on training years only**. It is refit
inside every walk-forward fold, and 29 February is handled explicitly.

**Features.** Only information available up to the end of day *d* (no future data).

**Evaluation.** Metrics are reported on **raw Tmax in °C**, not on the anomaly:
- MAE and RMSE on all test days;
- MAE on alert days, i.e. days where Tmax exceeds the Target B threshold (per-city 95th
  percentile of training data).

**Validation.** Expanding-window walk-forward with 1-year test blocks; no shuffling.

**Baselines.** Persistence (`Tmax(d+1) = Tmax(d)`) and climatology (`clim(doy(d+1))`).

**Data caveat.** Values come from Open-Meteo reanalysis (model-based), not station observations.

*Status: proposed on Day 1, to be confirmed with decisions D1 to D5 on Day 2.*
### Target B: heat-alert day (classification)

**Prediction target.** For a forecast issued at the end of local day *d*, the label is

    alert(d+1) = 1  if  Tmax(d+1) >= T_alert
                 0  otherwise

where `Tmax(d+1)` is the same quantity as in Target A (maximum of hourly `temperature_2m`
over the local calendar day d+1, `Africa/Tunis`). The comparison is `>=`, matching
`observed_alert` in the live-store contract.

**Threshold (decision D3, proposed default (a)).** `T_alert` is the **per-city 95th percentile of
daily Tmax (local day, Africa/Tunis) in the training rows of the current fold**. It is recomputed inside every
walk-forward fold by `compute_threshold(train_df)` in `src/threshold.py` and never uses
validation or test rows. The resulting value in °C is written to `reports/thresholds_by_fold.csv`
and stored in `model_B_meta.json` (`alert_threshold_c`).

- **Shared with Target A:** the same per-fold threshold defines the "alert days" on which
  Target A reports its **MAE on alert days** (Zaineb, EV-01). Both targets must call the same
  `compute_threshold()` so the two reports talk about the same days.
- **Class imbalance:** about 5% of days are alerts by construction (roughly 18 per year,
  almost all between June and September), so accuracy is meaningless (always predicting "no
  alert" scores about 95%). We use class weights (`class_weight` / `scale_pos_weight`) and never
  resample the test folds.
- Alert days come in clusters (heat waves), so a
  single test year holds only a handful of independent events.
- **Minimum events rule:** each test fold must contain at least **15 alert days**. If a fold has
  fewer, we switch to option (c) (90th percentile) or pool the test folds, and record it in the
  Decisions sheet.
- Seasonal note: with a whole-year percentile, nearly all alert days fall in June to September.
  This is intended: an alert means "unusually hot in absolute terms", which is what matters
  for health and electricity demand.

**Cost of errors.**
| Error | What happens | Cost |
|---|---|---|
| Missed alert (false negative) | People and services are not warned before a very hot day: no hydration advice, outdoor work not rescheduled, no extra grid capacity | **High**: health risk for elderly people, outdoor workers, children |
| False alarm (false positive) | Precautions taken for nothing | **Low to medium**: small cost each time, but too many false alarms erode trust ("alert fatigue") |

A missed alert is clearly worse, so we favour recall, but not at any price.

**Metric we optimize.** **Recall at a minimum precision of 0.50** (at most one false alarm
per true alert). Among cut-offs that reach precision >= 0.50 on the
validation folds, we pick the one with the highest recall (task MD-09). If no cut-off reaches
0.50, we fall back to the cut-off that maximizes F1 and say so in the report.

**Always reported, per fold and averaged:** precision, recall, F1, **PR-AUC** (the main
threshold-free score, since ROC-AUC looks flattering with 5% positives), the number of alert
days in the test fold, and the **no-skill PR-AUC** (the positive rate), which any model must beat.

**Baselines.**
- Persistence rule: alert tomorrow if today is an alert day.
- Climatology rule: score = frequency of alert days for that day of year in the training years.

*Status: proposed by Chaima on Day 1 (BU-04); D3 to be confirmed together on Day 2 (BU-08).*

## Baselines
## Scope and non-goals
## Risks and assumptions
## Grading requirements (from professor)