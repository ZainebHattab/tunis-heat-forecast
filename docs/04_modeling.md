# 04 Modeling

## Baselines (persistence, climatology)

Target A (`src/train_a.py`): persistence predicts tomorrow's Tmax as today's. Climatology
predicts the smoothed normal of tomorrow's day of year, fitted on the training rows. Both
are scored on the same test days as the models.
## Models and hyperparameters

Target A Ridge: standardized features, alpha chosen among 0.001, 0.01, 0.1, 1, 10, 30, 100 and 300 by MAE on
the last 365 training rows of each fold, then refit on all training rows of the fold.
## Cross-validation (expanding-window walk-forward)
## Experiment tracking (MLflow)
## Results log