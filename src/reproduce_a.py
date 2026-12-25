"""EV-05 swap review: reproduce Target A from a clean clone and hunt for leakage. Owner: Chaima.

    git clone https://github.com/ZainebHattab/tunis-heat-forecast.git review && cd review
    pip install -r requirements.txt
    python -m src.data.fetch --city tunis --start 2017-01-01      # or copy data/ from a teammate
    python -m src.reproduce_a                                      # -> reports/ev05_reproduction.md

1. Reruns ``src.train_a.evaluate`` (whatever models MODELS holds) and compares every number with
   the committed ``reports/table_A.csv`` and ``reports/metrics_A_by_fold.csv`` (tolerance: the
   rounding of the CSV files, 0.0015).
2. Runs automated leakage checks on Zaineb's pipeline (see LEAKAGE_CHECKS).
3. Writes the review to reports/ev05_reproduction.md with a ready-to-paste GitHub issue for each
   problem, and exits non-zero if anything failed.
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

TOLERANCE = 0.0015
METRICS = ["mae", "rmse", "mae_alert", "bias"]
POISON_C = 25.0

LEAKAGE_CHECKS = {
    "future_rows": "Changing every row after a date inside a test year leaves all predictions for target "
                   "days up to that date unchanged (no future row reaches features, models, climatology "
                   "or threshold).",
    "test_targets": "Changing only the Tmax of test days that are targets, never inputs, leaves those "
                    "predictions unchanged (the answer is not an input).",
    "train_before_test": "In every fold all training dates are before all test dates, and the blocks are disjoint.",
    "holdout_untouched": "No fold uses the rows kept for the final check (after the last test year).",
    "model_beats_noise": "Every model trained on shuffled targets is worse than climatology (a model "
                         "that still scores well on noise is reading the answer somewhere).",
}

MANUAL_CHECKS = [
    "Features use day d and earlier only (read src/features.py: shifts, rolling windows, day-of-year of d+1).",
    "Climatology and alert threshold are fitted inside each fold on training rows (src/train_a.py predict_fold).",
    "Hyperparameters are chosen on a validation block inside the training rows (Ridge: LastYearSplit).",
    "No scaler or encoder is fitted on the full table before splitting.",
    "The numbers in Models & Metrics (table A) match reports/table_A.csv.",
]


def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --------------------------------------------------------------------------------------
# 1. Reproduction
# --------------------------------------------------------------------------------------
def compare_tables(new: pd.DataFrame, old: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row per (keys, metric): committed value, reproduced value, difference, ok."""
    m = old.merge(new, on=keys, how="outer", suffixes=("_committed", "_reproduced"), indicator=True)
    rows = []
    for r in m.to_dict("records"):
        for metric in METRICS:
            a, b = r.get(f"{metric}_committed"), r.get(f"{metric}_reproduced")
            both_nan = pd.isna(a) and pd.isna(b)
            diff = np.nan if (pd.isna(a) or pd.isna(b)) else abs(float(a) - float(b))
            rows.append({**{k: r[k] for k in keys}, "metric": metric, "committed": a, "reproduced": b,
                         "diff": diff, "ok": bool(both_nan or (pd.notna(diff) and diff <= TOLERANCE)),
                         "presence": r["_merge"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 2. Leakage checks
# --------------------------------------------------------------------------------------
def _fold_predictions(df, train_pos, test_pos, models):
    from src.train_a import predict_fold

    return predict_fold(df, train_pos, test_pos, models).set_index(["model", "date"])["y_pred"]


def check_future_rows(df, splits, models) -> tuple[bool, str]:
    worst = 0.0
    for tr, te in splits:
        dates = df["date"].iloc[te]
        cut = dates.iloc[len(dates) // 2]
        poisoned = df.copy()
        after = poisoned["date"] > cut
        for col in ["tmax", "tmin", "tmean", "humidity_mean", "wind_max", "pressure_mean", "cloud_mean"]:
            poisoned.loc[after, col] = poisoned.loc[after, col] + POISON_C
        a = _fold_predictions(df, tr, te, models)
        b = _fold_predictions(poisoned, tr, te, models)
        keep = a.index.get_level_values("date") <= cut
        worst = max(worst, float(np.nanmax(np.abs(a[keep].to_numpy() - b.loc[a[keep].index].to_numpy()))))
    return worst < 1e-9, f"largest change in a prediction before the cut: {worst:.2e} °C"


def check_test_targets(df, splits, models) -> tuple[bool, str]:
    """Poison the Tmax of the last day of each test block (a target only, never an input of the
    predictions that are compared)."""
    worst = 0.0
    for tr, te in splits:
        last = te[-1]
        poisoned = df.copy()
        poisoned.loc[poisoned.index[last], "tmax"] += POISON_C
        a = _fold_predictions(df, tr, te, models)
        b = _fold_predictions(poisoned, tr, te, models)
        target_last = df["date"].iloc[last]
        keep = a.index.get_level_values("date") == target_last
        if keep.any():
            worst = max(worst, float(np.nanmax(np.abs(a[keep].to_numpy() - b.loc[a[keep].index].to_numpy()))))
    return worst < 1e-9, f"largest change when only the answer changes: {worst:.2e} °C"


def check_train_before_test(df, splits) -> tuple[bool, str]:
    bad = [k for k, (tr, te) in enumerate(splits, 1)
           if df["date"].iloc[tr].max() >= df["date"].iloc[te].min() or set(tr) & set(te)]
    return not bad, "all folds ordered and disjoint" if not bad else f"problem in folds {bad}"


def check_holdout(df, splits) -> tuple[bool, str]:
    last_test = max(df["date"].iloc[te].max() for _, te in splits)
    used = np.unique(np.concatenate([np.concatenate([tr, te]) for tr, te in splits]))
    after = int((df["date"].iloc[used] > last_test).sum())
    n_hold = int((df["date"] > last_test).sum())
    return after == 0, f"{n_hold} rows kept aside after {last_test.date()}, {after} of them used"


def check_shuffled(df, splits, models, seed=0) -> tuple[bool, str]:
    from src.train_a import evaluate

    if not models:
        return True, "no trained model in MODELS yet (only baselines): nothing to check"
    rng = np.random.default_rng(seed)
    shuffled = df.copy()
    shuffled["tmax"] = rng.permutation(shuffled["tmax"].to_numpy())
    _, _, table, _ = evaluate(shuffled, models, splits=splits)
    clim = table.loc["climatology", "mae"]
    worse = {m: table.loc[m, "mae"] for m in models if table.loc[m, "mae"] < clim - 0.05}
    return not worse, ("every model is no better than climatology on shuffled data"
                       if not worse else f"models still good on noise: {worse}")


def run_leakage_checks(df, models) -> pd.DataFrame:
    from src.splits import walk_forward_splits

    splits = list(walk_forward_splits(df))
    results = {
        "future_rows": check_future_rows(df, splits, models),
        "test_targets": check_test_targets(df, splits, models),
        "train_before_test": check_train_before_test(df, splits),
        "holdout_untouched": check_holdout(df, splits),
        "model_beats_noise": check_shuffled(df, splits, models),
    }
    return pd.DataFrame([{"check": k, "rule": LEAKAGE_CHECKS[k], "passed": ok, "detail": d}
                         for k, (ok, d) in results.items()])


# --------------------------------------------------------------------------------------
# 3. Report
# --------------------------------------------------------------------------------------
def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.4f}" if isinstance(v, float) else str(v))
                                     for v in r) + " |")
    return "\n".join(out)


def write_report(path: Path, table_cmp, fold_cmp, leak, models) -> list[str]:
    import sklearn

    issues = []
    bad_t = table_cmp[~table_cmp["ok"]]
    bad_f = fold_cmp[~fold_cmp["ok"]]
    if len(bad_t) or len(bad_f):
        issues.append(("EV-05: Target A numbers do not reproduce from a clean clone",
                       f"{len(bad_t)} values of table_A and {len(bad_f)} per-fold values differ by more than "
                       f"{TOLERANCE}. See reports/ev05_reproduction.md. Possible causes: data pulled on another "
                       "day (archive revisions), library versions, randomness without a fixed seed."))
    for r in leak[~leak["passed"]].itertuples():
        issues.append((f"EV-05: leakage check failed: {r.check}", f"{r.rule}\nResult: {r.detail}"))

    head = [
        "# EV-05: reproduction of Target A and leakage review",
        "",
        f"- Reviewer: Chaima, {datetime.now():%Y-%m-%d %H:%M}",
        f"- Commit: `{_git('rev-parse', 'HEAD')}` on branch `{_git('rev-parse', '--abbrev-ref', 'HEAD')}`",
        f"- Python {platform.python_version()}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}, "
        f"numpy {np.__version__}",
        f"- Models found in `MODELS`: {', '.join(models) or 'none (baselines only)'}",
        "",
        f"**Verdict: {'reproduced' if not (len(bad_t) or len(bad_f)) else 'NOT reproduced'}; "
        f"{'no leakage found by the automated checks' if leak['passed'].all() else 'LEAKAGE CHECK FAILED'}.**",
        "",
        "## 1. Table A: committed vs reproduced",
        "",
        _md_table(table_cmp.drop(columns=["presence"])),
        "",
        f"Per-fold values: {int(fold_cmp['ok'].sum())} of {len(fold_cmp)} within {TOLERANCE}"
        + (" (all match)." if bad_f.empty else ". Differences:\n\n" + _md_table(bad_f.drop(columns=["presence"]))),
        "",
        "## 2. Automated leakage checks",
        "",
        _md_table(leak[["check", "passed", "detail"]]),
        "",
        *[f"- **{k}**: {v}" for k, v in LEAKAGE_CHECKS.items()],
        "",
        "## 3. Manual checklist (tick after reading the code)",
        "",
        *[f"- [ ] {c}" for c in MANUAL_CHECKS],
        "",
        "## 4. Issues to open on GitHub",
        "",
    ]
    if not issues:
        head.append("None from the automated part. Add any problem found in the manual checklist.")
    for title, body in issues:
        head += [f"### {title}", "", body, ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(head) + "\n", encoding="utf-8")
    return [t for t, _ in issues]


def main(argv=None) -> int:
    from src.data.fetch import load_daily
    from src.train_a import MODELS, evaluate

    p = argparse.ArgumentParser()
    p.add_argument("--city", default="tunis")
    p.add_argument("--data", default="data")
    p.add_argument("--reports", default="reports")
    p.add_argument("--out", default="reports/ev05_reproduction.md")
    args = p.parse_args(argv)

    df = load_daily(args.city, args.data)
    reports = Path(args.reports)
    _, by_fold, table, _ = evaluate(df)
    table_cmp = compare_tables(table.reset_index(), pd.read_csv(reports / "table_A.csv"), ["model"])
    fold_cmp = compare_tables(by_fold, pd.read_csv(reports / "metrics_A_by_fold.csv"), ["model", "fold"])
    leak = run_leakage_checks(df, MODELS)
    issues = write_report(Path(args.out), table_cmp, fold_cmp, leak, list(MODELS))

    print(leak[["check", "passed", "detail"]].to_string(index=False))
    print(f"\nTable A values within tolerance: {int(table_cmp['ok'].sum())}/{len(table_cmp)}; "
          f"per fold: {int(fold_cmp['ok'].sum())}/{len(fold_cmp)}")
    print(f"Review written to {args.out}")
    for t in issues:
        print("ISSUE TO OPEN:", t)
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
