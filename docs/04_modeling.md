# 04 Modeling

## Baselines (persistence, climatology)

Target A (`src/train_a.py`): persistence predicts tomorrow's Tmax as today's. Climatology
predicts the smoothed normal of tomorrow's day of year, fitted on the training rows. Both
are scored on the same test days as the models.
## Models and hyperparameters
## Cross-validation (expanding-window walk-forward)
## Experiment tracking (MLflow)
## Results log