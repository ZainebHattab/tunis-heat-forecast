## Task
<!-- Task ID and title, e.g. DP-02: features.py -->

## What changed
-

## How to test
<!-- Commands to run, e.g. pytest tests/test_features.py -->

## Checklist (author)
- [ ] Title starts with the task ID
- [ ] One task per PR
- [ ] Tests added/updated and `pytest` passes locally
- [ ] No data, models, or secrets committed
- [ ] Time-based split only; climatology/threshold/scaling fitted on training data only
- [ ] Features come from `src/features.py` (no duplicated feature code)
- [ ] Docs / README updated if behavior changed

## Review checklist (reviewer)
- [ ] No data leakage (nothing from the future or from test years used to fit)
- [ ] Code is readable and tests are meaningful
- [ ] Approved, then squash and merge