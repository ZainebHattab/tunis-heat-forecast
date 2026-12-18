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
## Target B definition (classification)
## Baselines
## Scope and non-goals
## Risks and assumptions
## Grading requirements (from professor)