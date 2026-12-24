# 03 Data Preparation

## Cleaning
## Climatology and anomaly computation (training years only)
## Feature engineering (src/features.py)

The row of day d predicts day d+1. Features: Tmax of days d, d-1, d-2 and d-6, its 3 and
7-day means, Tmin, Tmean, humidity, wind, pressure and its daily change, cloud,
precipitation, and the target day of year as sine and cosine. Target A adds the anomaly of
day d, using a climatology fitted on the training rows only.
## Target construction
## Train/validation/test strategy (time-based, walk-forward)
## Leakage prevention