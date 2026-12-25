"""Target B (heat-alert day) modelling: MD-07, MD-08, MD-09, MD-11, EV-02, EV-04. Owner: Chaima.

    python -m src.train_b                   # train, evaluate, save model_B + reports
    python -m src.train_b --no-mlflow       # same without MLflow logging

What it does, all inside walk-forward folds (rule: never shuffle, never touch test rows):

1. For each outer fold: threshold (D3) from the training rows only; labels alert(d+1).
2. Inner validation = the last 365 days of the training rows. Every candidate (logistic
   regression L2, random forest, LightGBM; with and without class weights) is fitted on the
   inner-train part and scored on the inner validation (PR-AUC). LightGBM early stopping uses
   this validation block, never the test fold.
3. Per model family, the configuration with the best mean validation PR-AUC is kept (MD-07,
   MD-08). Its decision cut-off is chosen on the pooled validation predictions: highest recall
   with precision >= 0.50, else best F1 (MD-09, metric from BU-04). Reliability curve saved.
4. The kept configurations are refitted on the full training rows and evaluated on the test
   fold at that cut-off, next to the two baselines (EV-02). Confusion matrices and PR curves.
5. Permutation importance of the best model on the last fold (EV-04).
6. The best model is refitted on all labelled rows and saved with its metadata (MD-11).

Features come from src/features.py (DP-02) and folds from src/splits.py (DP-04).
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.baselines_b import evaluate_baselines  # noqa: E402
from src.feature_source import get_feature_builder  # noqa: E402, F401  (re-exported)
from src.threshold import _as_positions, compute_threshold, get_splits, make_target_b  # noqa: E402

log = logging.getLogger("train_b")

MIN_PRECISION = 0.50  # BU-04: recall at a minimum precision of 0.50
INNER_VAL_DAYS = 365
SEED = 42

INK, MUTED = "#1f2933", "#7b8794"
COLORS = {"logreg": "#2563eb", "random_forest": "#059669", "lightgbm": "#c2410c",
          "persistence": "#7b8794", "climatology": "#a78bfa"}


# --------------------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------------------
@dataclass
class Candidate:
    family: str
    name: str
    params: dict = field(default_factory=dict)

    def build(self, y_train: np.ndarray):
        p = dict(self.params)
        if self.family == "logreg":
            return make_pipeline(
                StandardScaler(),
                LogisticRegression(penalty="l2", max_iter=2000, random_state=SEED, **p),
            )
        if self.family == "random_forest":
            return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED, **p)
        if self.family == "lightgbm":
            import lightgbm as lgb

            if p.pop("balanced", False):
                pos = max(int(y_train.sum()), 1)
                p["scale_pos_weight"] = (len(y_train) - pos) / pos
            return lgb.LGBMClassifier(
                n_estimators=1000, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                verbose=-1, **p,
            )
        raise ValueError(self.family)


def default_candidates(use_lightgbm: bool = True) -> list[Candidate]:
    cands = []
    for C in (0.1, 1.0, 10.0):
        for cw in (None, "balanced"):
            cands.append(Candidate("logreg", f"logreg_C{C}_{cw or 'none'}", {"C": C, "class_weight": cw}))
    for leaf in (3, 10):
        cands.append(Candidate("random_forest", f"rf_leaf{leaf}_balanced",
                               {"min_samples_leaf": leaf, "class_weight": "balanced_subsample"}))
    cands.append(Candidate("random_forest", "rf_leaf10_none", {"min_samples_leaf": 10}))
    if use_lightgbm:
        try:
            import lightgbm  # noqa: F401

            cands.append(Candidate("lightgbm", "lgbm_none", {}))
            cands.append(Candidate("lightgbm", "lgbm_balanced", {"balanced": True}))
        except ImportError:
            warnings.warn("lightgbm not installed: boosting skipped", stacklevel=2)
    return cands


def _fit(cand: Candidate, X, y, X_val=None, y_val=None, n_estimators: int | None = None):
    """Fit a candidate. LightGBM: early stopping on (X_val, y_val) or a fixed n_estimators."""
    model = cand.build(y)
    if cand.family == "lightgbm":
        import lightgbm as lgb

        if n_estimators is not None:
            model.set_params(n_estimators=n_estimators)
            model.fit(X, y)
        else:
            model.fit(X, y, eval_set=[(X_val, y_val)], eval_metric="average_precision",
                      callbacks=[lgb.early_stopping(50, verbose=False)])
    else:
        model.fit(X, y)
    return model


def _proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


# --------------------------------------------------------------------------------------
# Metrics and cut-off (MD-09)
# --------------------------------------------------------------------------------------
def choose_cutoff(y: np.ndarray, p: np.ndarray, min_precision: float = MIN_PRECISION) -> tuple[float, str]:
    """Highest recall with precision >= min_precision; else best F1. Returns (cutoff, rule)."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]  # last point has no threshold
    ok = prec >= min_precision
    if ok.any():
        best = np.flatnonzero(ok)[np.argmax(rec[ok])]
        return float(thr[best]), f"max recall at precision >= {min_precision}"
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1)]), "max F1 (precision target not reachable)"


def metrics_at(y, p, cutoff) -> dict:
    y = np.asarray(y).astype(int)
    pred = p >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, p) if y.sum() else np.nan,
        "alert_days": int(y.sum()),
        "positive_rate": float(y.mean()),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


# --------------------------------------------------------------------------------------
# Main experiment
# --------------------------------------------------------------------------------------
def _labelled(X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    return (y.notna() & X.notna().all(axis=1)).to_numpy()


def run_experiment(daily_df: pd.DataFrame, splits=None, candidates=None, out_dir="reports",
                   models_dir="models", use_mlflow=True, save_model=True) -> dict:
    out, fig_dir = Path(out_dir), Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = daily_df.sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    build_features, feature_cols, feature_source = get_feature_builder()
    X_all = build_features(df)
    splits = list(splits if splits is not None else get_splits(df))
    candidates = candidates or default_candidates()
    splits_source = "src.splits" if _has_module("src.splits") else "provisional_splits"

    val_rows, test_rows, fold_info = [], [], []
    for k, (tr, te) in enumerate(splits, start=1):
        tr, te = _as_positions(tr, len(df)), _as_positions(te, len(df))
        train, test = df.iloc[tr], df.iloc[te]
        thr = compute_threshold(train)
        y_tr = make_target_b(train, thr)  # tomorrow inside the training block only
        y_te = make_target_b(df, thr).iloc[te]
        m_tr, m_te = _labelled(X_all.iloc[tr], y_tr), _labelled(X_all.iloc[te], y_te)
        Xtr, ytr = X_all.iloc[tr][m_tr], y_tr[m_tr].astype(int).to_numpy()
        Xte, yte = X_all.iloc[te][m_te], y_te[m_te].astype(int).to_numpy()
        dtr = train["date"].to_numpy()[m_tr]

        # inner validation: last INNER_VAL_DAYS of the training rows
        val_start = dtr.max() - np.timedelta64(INNER_VAL_DAYS - 1, "D")
        inner = dtr < val_start
        Xi, yi, Xv, yv = Xtr[inner], ytr[inner], Xtr[~inner], ytr[~inner]
        fold_info.append({"fold": k, "test_year": int(test["date"].dt.year.iloc[0]),
                          "threshold_c": round(thr, 2), "train_rows": int(len(ytr)),
                          "val_alert_days": int(yv.sum()), "test_alert_days": int(yte.sum())})
        log.info("Fold %d: threshold %.2f °C, %d alert days in validation, %d in test", k, thr, yv.sum(), yte.sum())

        for cand in candidates:
            m = _fit(cand, Xi, yi, Xv, yv)
            n_est = getattr(m, "best_iteration_", None) or None
            pv = _proba(m, Xv)
            val_rows.append({"fold": k, "family": cand.family, "candidate": cand.name,
                             "val_pr_auc": average_precision_score(yv, pv) if yv.sum() else np.nan,
                             "n_estimators": n_est, "y": yv, "p": pv})
            # refit on the full training rows (LightGBM keeps the early-stopped size)
            mf = _fit(cand, Xtr, ytr, n_estimators=n_est) if cand.family == "lightgbm" else _fit(cand, Xtr, ytr)
            test_rows.append({"fold": k, "family": cand.family, "candidate": cand.name,
                              "y": yte, "p": _proba(mf, Xte), "dates": test["date"].to_numpy()[m_te]})

    val = pd.DataFrame(val_rows)
    ranking = (val.groupby(["family", "candidate"])["val_pr_auc"].mean()
               .reset_index().sort_values("val_pr_auc", ascending=False))
    ranking.to_csv(out / "model_selection_B.csv", index=False)
    best_per_family = ranking.groupby("family").head(1).set_index("family")["candidate"].to_dict()

    # cut-off per kept configuration, from pooled validation predictions (MD-09)
    cutoffs = {}
    for fam, cname in best_per_family.items():
        v = val[val["candidate"] == cname]
        y_pool, p_pool = np.concatenate(v["y"].to_list()), np.concatenate(v["p"].to_list())
        cutoffs[cname] = choose_cutoff(y_pool, p_pool)

    # test metrics (EV-02)
    test = pd.DataFrame(test_rows)
    per_fold = []
    for fam, cname in best_per_family.items():
        cut, _ = cutoffs[cname]
        for r in test[test["candidate"] == cname].itertuples():
            per_fold.append({"fold": r.fold, "model": fam, "config": cname, "cutoff": round(cut, 4),
                             **metrics_at(r.y, r.p, cut)})
    base = evaluate_baselines(df, splits)
    for r in base.itertuples():
        per_fold.append({"fold": r.fold, "model": r.model, "config": r.model, "cutoff": r.cutoff,
                         "precision": r.precision, "recall": r.recall, "f1": r.f1, "pr_auc": r.pr_auc,
                         "alert_days": r.alert_days, "positive_rate": r.positive_rate,
                         "tp": np.nan, "fp": np.nan, "fn": np.nan, "tn": np.nan})
    per_fold = pd.DataFrame(per_fold).sort_values(["model", "fold"])
    num = ["precision", "recall", "f1", "pr_auc", "positive_rate"]
    per_fold[num] = per_fold[num].astype(float).round(4)
    per_fold.to_csv(out / "metrics_B_by_fold.csv", index=False)
    table_b = (per_fold.groupby("model")
               .agg(precision=("precision", "mean"), recall=("recall", "mean"), f1=("f1", "mean"),
                    pr_auc=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
                    alert_days_in_test=("alert_days", "sum"), no_skill_pr_auc=("positive_rate", "mean"))
               .round(3).sort_values("pr_auc", ascending=False))
    table_b.to_csv(out / "table_B.csv")

    best_family = ranking.iloc[0]["family"]
    best_cand_name = best_per_family[best_family]
    best_cand = next(c for c in candidates if c.name == best_cand_name)
    best_cut, cut_rule = cutoffs[best_cand_name]

    _plot_reliability(val[val["candidate"] == best_cand_name], fig_dir / "reliability_B.png", best_cand_name)
    _plot_pr_curves(test, best_per_family, fig_dir / "pr_curves_B.png")
    _plot_confusion(per_fold[per_fold["config"] == best_cand_name], fig_dir / "confusion_B.png", best_cand_name)

    # feature importance on the last fold's validation block (EV-04)
    imp = _feature_importance(df, X_all, splits[-1], best_cand, feature_cols)
    imp.to_csv(out / "feature_importance_B.csv", index=False)
    _plot_importance(imp, fig_dir / "feature_importance_B.png", best_cand_name)

    holdout = _evaluate_holdout(df, X_all, splits, best_cand, best_cut, val)
    if holdout is not None:
        pd.DataFrame([holdout]).to_csv(out / "holdout_B.csv", index=False)

    summary = {
        "provisional": feature_source != "src.features" or splits_source != "src.splits",
        "feature_source": feature_source,
        "splits_source": splits_source,
        "folds": fold_info,
        "best_per_family": best_per_family,
        "best_model": best_cand_name,
        "decision_cutoff": round(best_cut, 4),
        "cutoff_rule": cut_rule,
        "table_B": table_b.reset_index().to_dict(orient="records"),
        "holdout": holdout,
    }

    if save_model:
        summary["model_files"] = _save_final_model(df, X_all, best_cand, feature_cols, best_cut, cut_rule,
                                                   feature_source, splits_source, models_dir,
                                                   val, summary)
    if use_mlflow:
        summary["mlflow_run_id"] = _log_mlflow(summary, per_fold, out, candidates)
        if save_model:  # write the run id into the metadata
            meta_path = Path(models_dir) / "model_B_meta.json"
            meta = json.loads(meta_path.read_text())
            meta["mlflow_run_id"] = summary["mlflow_run_id"]
            meta_path.write_text(json.dumps(meta, indent=2))
    (out / "train_B_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


# --------------------------------------------------------------------------------------
# Final check on the held-out year (2026, kept aside by src/splits.py)
# --------------------------------------------------------------------------------------
def _evaluate_holdout(df, X_all, splits, cand, cutoff, val) -> dict | None:
    """Fit the chosen model on every row up to the last test fold, score the rows after it.

    Nothing about the model or the cut-off was chosen on these rows, so this is the cleanest
    estimate we have. Returns None when there are no rows after the last test fold.
    """
    last_test = _as_positions(splits[-1][1], len(df))
    end = df["date"].iloc[last_test].max()
    tr = np.flatnonzero(df["date"] <= end)
    ho = np.flatnonzero(df["date"] > end)
    if len(ho) == 0:
        return None
    train = df.iloc[tr]
    thr = compute_threshold(train)
    y_tr = make_target_b(train, thr)
    y_ho = make_target_b(df, thr).iloc[ho]
    m_tr, m_ho = _labelled(X_all.iloc[tr], y_tr), _labelled(X_all.iloc[ho], y_ho)
    if m_ho.sum() == 0:
        return None
    n_est = None
    if cand.family == "lightgbm":
        n_est = int(np.nanmedian(val[val["candidate"] == cand.name]["n_estimators"].astype(float)))
    model = _fit(cand, X_all.iloc[tr][m_tr], y_tr[m_tr].astype(int).to_numpy(), n_estimators=n_est) \
        if n_est else _fit(cand, X_all.iloc[tr][m_tr], y_tr[m_tr].astype(int).to_numpy())
    p = _proba(model, X_all.iloc[ho][m_ho])
    y = y_ho[m_ho].astype(int).to_numpy()
    # persistence on the same days, for comparison
    pers = (df["tmax"].iloc[ho][m_ho].to_numpy() >= thr).astype(float)
    res = {
        "model": cand.name,
        "holdout_start": str(df["date"].iloc[ho].min().date()),
        "holdout_end": str(df["date"].iloc[ho].max().date()),
        "days": int(len(y)),
        "threshold_c": round(thr, 2),
        "cutoff": round(cutoff, 4),
        **{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
           for k, v in metrics_at(y, p, cutoff).items()},
        "persistence_f1": round(float(f1_score(y, pers >= 0.5, zero_division=0)), 4),
    }
    log.info("Holdout %s -> %s: %d alert days, F1 %.3f (persistence %.3f)", res["holdout_start"],
             res["holdout_end"], res["alert_days"], res["f1"], res["persistence_f1"])
    return res


# --------------------------------------------------------------------------------------
# Final model and metadata (MD-11)
# --------------------------------------------------------------------------------------
def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _save_final_model(df, X_all, cand, feature_cols, cutoff, cut_rule, feature_source, splits_source,
                      models_dir, val, summary) -> dict:
    thr = compute_threshold(df)
    y = make_target_b(df, thr)
    m = _labelled(X_all, y)
    X, yy = X_all[m], y[m].astype(int).to_numpy()
    n_est = None
    if cand.family == "lightgbm":
        n_est = int(np.nanmedian(val[val["candidate"] == cand.name]["n_estimators"].astype(float)))
    model = _fit(cand, X, yy, n_estimators=n_est) if n_est else _fit(cand, X, yy)
    d = Path(models_dir)
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, d / "model_B.pkl")
    versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                "pandas": pd.__version__, "numpy": np.__version__}
    if cand.family == "lightgbm":
        import lightgbm

        versions["lightgbm"] = lightgbm.__version__
    dates = df["date"][m]
    probe_row = X.iloc[[-1]]
    meta = {
        "target": "B",
        "model_name": cand.name,
        "model_version": f"B:{cand.name}" + ("_provisional" if summary["provisional"] else ""),
        "feature_columns": feature_cols,
        "feature_source": feature_source,
        "splits_source": splits_source,
        "city": str(df["city"].iloc[0]),
        "train_start": str(dates.min().date()),
        "train_end": str(dates.max().date()),
        "alert_threshold_c": round(thr, 2),
        "threshold_rule": "95th percentile of daily Tmax over the training rows (D3 option a)",
        "decision_cutoff": round(cutoff, 4),
        "cutoff_rule": cut_rule,
        "params": cand.params | ({"n_estimators": n_est} if n_est else {}),
        "library_versions": versions,
        "mlflow_run_id": None,
        "features_git_commit": _git_commit(),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provisional": summary["provisional"],
        # known prediction, to check a reload in a clean environment (MD-11 DoD)
        "check_prediction": {"as_of_date": str(dates.iloc[-1].date()),
                             "heat_alert_prob": round(float(_proba(model, probe_row)[0]), 6)},
    }
    (d / "model_B_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("Saved %s and its metadata", d / "model_B.pkl")
    return {"model": str(d / "model_B.pkl"), "meta": str(d / "model_B_meta.json")}


def check_saved_model(daily_df: pd.DataFrame, models_dir="models") -> bool:
    """Reload model_B and reproduce the probability stored in its metadata."""
    meta = json.loads((Path(models_dir) / "model_B_meta.json").read_text())
    model = joblib.load(Path(models_dir) / "model_B.pkl")
    build, _, _ = get_feature_builder()
    df = daily_df.sort_values("date").reset_index(drop=True)
    X = build(df)
    row = X[pd.to_datetime(df["date"]) == pd.Timestamp(meta["check_prediction"]["as_of_date"])][meta["feature_columns"]]
    p = float(_proba(model, row)[0])
    return abs(p - meta["check_prediction"]["heat_alert_prob"]) < 1e-6


# --------------------------------------------------------------------------------------
# MLflow
# --------------------------------------------------------------------------------------
def _log_mlflow(summary, per_fold, out, candidates) -> str | None:
    """Same convention as src/train_a.py: experiment ``target_B``, one run per model, metrics
    logged per fold (step = fold) plus ``mean_<metric>``. Reports and figures are attached to
    the run of the chosen model, whose ID goes into model_B_meta.json."""
    try:
        import mlflow
    except ImportError:
        warnings.warn("mlflow not installed: skipping logging", stacklevel=2)
        return None
    mlflow.set_experiment("target_B")
    params = {c.name: c.params for c in candidates}
    best_run_id = None
    for model_name, rows in per_fold.groupby("model"):
        config = rows["config"].iloc[0]
        with mlflow.start_run(run_name=model_name) as run:
            mlflow.set_tags({"target": "B", "config": config, "feature_source": summary["feature_source"],
                             "splits_source": summary["splits_source"]})
            mlflow.log_params({"config": config, "cutoff": float(rows["cutoff"].iloc[0]),
                               **{k: str(v) for k, v in params.get(config, {}).items()}})
            for r in rows.itertuples():
                for m in ("precision", "recall", "f1", "pr_auc"):
                    v = getattr(r, m)
                    if pd.notna(v):
                        mlflow.log_metric(m, float(v), step=int(r.fold))
                mlflow.log_metric("alert_days", float(r.alert_days), step=int(r.fold))
            for m in ("precision", "recall", "f1", "pr_auc"):
                mlflow.log_metric(f"mean_{m}", float(rows[m].mean()))
            if config == summary["best_model"]:
                mlflow.set_tag("chosen", "true")
                mlflow.log_params({"cutoff_rule": summary["cutoff_rule"], "min_precision": MIN_PRECISION})
                if summary.get("holdout"):
                    for m in ("precision", "recall", "f1", "pr_auc"):
                        mlflow.log_metric(f"holdout_{m}", float(summary["holdout"][m]))
                for f in ["metrics_B_by_fold.csv", "table_B.csv", "model_selection_B.csv", "holdout_B.csv"]:
                    if (out / f).exists():
                        mlflow.log_artifact(str(out / f))
                for f in (out / "figures").glob("*_B.png"):
                    mlflow.log_artifact(str(f), artifact_path="figures")
                best_run_id = run.info.run_id
    return best_run_id


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


def _plot_reliability(v, path, name):
    y, p = np.concatenate(v["y"].to_list()), np.concatenate(v["p"].to_list())
    frac, mean_p = calibration_curve(y, p, n_bins=8, strategy="quantile")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [3, 2]})
    a1.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="Perfect calibration")
    a1.plot(mean_p, frac, marker="o", color=COLORS.get(v["family"].iloc[0], INK), label=name)
    _style(a1, "Reliability curve (validation folds)", "Mean predicted probability", "Observed alert share")
    a1.legend(frameon=False, fontsize=9)
    a2.hist(p, bins=20, color=MUTED)
    a2.set_yscale("log")
    _style(a2, "Predicted probabilities", "probability", "days (log)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_pr_curves(test, best_per_family, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    pos_rate = None
    for fam, cname in best_per_family.items():
        t = test[test["candidate"] == cname]
        y, p = np.concatenate(t["y"].to_list()), np.concatenate(t["p"].to_list())
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=COLORS[fam], lw=2, label=f"{fam} (PR-AUC {average_precision_score(y, p):.2f})")
        pos_rate = y.mean()
    ax.axhline(pos_rate, color=MUTED, ls="--", lw=1, label=f"No skill ({pos_rate:.2f})")
    ax.axhline(MIN_PRECISION, color=INK, ls=":", lw=1, label=f"Precision target {MIN_PRECISION}")
    _style(ax, "Precision-recall on test folds (pooled)", "Recall", "Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_confusion(rows, path, name):
    n = len(rows)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.2))
    for ax, r in zip(np.atleast_1d(axes), rows.itertuples()):
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", color=INK if cm[i, j] < cm.max() / 2 else "white")
        ax.set_xticks([0, 1], ["no alert", "alert"])
        ax.set_yticks([0, 1], ["no alert", "alert"])
        _style(ax, f"Fold {r.fold}", "Predicted", "Observed")
    fig.suptitle(f"Confusion matrices, {name}", x=0.02, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _feature_importance(df, X_all, last_split, cand, feature_cols) -> pd.DataFrame:
    tr, _ = last_split
    tr = _as_positions(tr, len(df))
    train = df.iloc[tr]
    thr = compute_threshold(train)
    y = make_target_b(train, thr)
    m = _labelled(X_all.iloc[tr], y)
    X, yy = X_all.iloc[tr][m], y[m].astype(int).to_numpy()
    d = train["date"].to_numpy()[m]
    inner = d < d.max() - np.timedelta64(INNER_VAL_DAYS - 1, "D")
    model = _fit(cand, X[inner], yy[inner], X[~inner], yy[~inner])
    r = permutation_importance(model, X[~inner], yy[~inner], scoring="average_precision",
                               n_repeats=10, random_state=SEED)
    return (pd.DataFrame({"feature": feature_cols, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False))


def _plot_importance(imp, path, name):
    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#2563eb", alpha=0.85)
    _style(ax, f"Permutation importance (drop in PR-AUC), {name}", "PR-AUC drop", None)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _main():
    from src.data.fetch import load_daily

    p = argparse.ArgumentParser()
    p.add_argument("--city", default="tunis")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="reports")
    p.add_argument("--models", default="models")
    p.add_argument("--no-mlflow", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = load_daily(args.city, args.data)
    s = run_experiment(df, out_dir=args.out, models_dir=args.models, use_mlflow=not args.no_mlflow)
    print(pd.DataFrame(s["table_B"]).to_string(index=False))
    print(f"\nBest model: {s['best_model']}, cut-off {s['decision_cutoff']} ({s['cutoff_rule']})")
    if s.get("holdout"):
        h = s["holdout"]
        print(f"Held-out {h['holdout_start']} -> {h['holdout_end']}: {h['alert_days']} alert days, "
              f"precision {h['precision']}, recall {h['recall']}, F1 {h['f1']} (persistence F1 {h['persistence_f1']})")
    print("Reload check:", "OK" if check_saved_model(df, args.models) else "FAILED")
    if s["provisional"]:
        print("\nPROVISIONAL results (temporary features and/or splits): do not report these numbers.")


if __name__ == "__main__":
    _main()
