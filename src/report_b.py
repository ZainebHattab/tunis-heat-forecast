"""Fill the RP-04 report sections with the real numbers (EV-02, EV-04, RP-04). Owner: Chaima.

    python -m src.report_b

Reads reports/ and models/ (written by src.train_b, src.threshold, src.source_gap) and renders
docs/report/RP-04_template.md into docs/report/RP-04_chaima.md. Every number in the generated
text comes from a file, so the report and the Models & Metrics sheet cannot drift apart.
Sentences marked "Draft reading" are generated from the numbers: read them, then keep or
rewrite them in the template. Tokens it cannot know stay as {{TODO ...}}.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

NAMES = {
    "persistence": "Persistence",
    "climatology": "Climatology",
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "lightgbm": "LightGBM",
}


def _f(x, nd=2) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{float(x):.{nd}f}"


def table_b_markdown(table: pd.DataFrame) -> str:
    rows = ["| Model | Precision | Recall | F1 | PR-AUC (± sd) | Alert days in test |",
            "|---|---|---|---|---|---|"]
    for r in table.itertuples():
        rows.append(f"| {NAMES.get(r.model, r.model)} | {_f(r.precision)} | {_f(r.recall)} | {_f(r.f1)} | "
                    f"{_f(r.pr_auc)} ± {_f(r.pr_auc_std)} | {int(r.alert_days_in_test)} |")
    rows.append(f"| No skill (share of alert days) | | | | {_f(table['no_skill_pr_auc'].iloc[0])} | |")
    return "\n".join(rows) + "\n\n*Table B. Test folds, mean over folds (`reports/table_B.csv`).*"


def results_reading(table: pd.DataFrame, per_fold: pd.DataFrame, best_family: str) -> str:
    t = table.set_index("model")
    base = t.loc[[m for m in ("persistence", "climatology") if m in t.index]]
    best_base = base["pr_auc"].idxmax()
    b, bb = t.loc[best_family], t.loc[best_base]
    rows = per_fold[per_fold["model"] == best_family].sort_values("fold")
    alert_days = ", ".join(str(int(a)) for a in rows["alert_days"])
    f1_min, f1_max = rows["f1"].min(), rows["f1"].max()
    prec_ok = (rows["precision"] >= 0.5).sum()
    beats = b["pr_auc"] > bb["pr_auc"]
    s = [
        f"*Draft reading (generated from the numbers, check before keeping).* "
        f"{NAMES[best_family]} is the model chosen on the validation blocks. On the test folds it reaches a "
        f"PR-AUC of {_f(b['pr_auc'])} (± {_f(b['pr_auc_std'])} across folds), against {_f(bb['pr_auc'])} for the "
        f"best baseline ({NAMES[best_base].lower()}) and {_f(t['no_skill_pr_auc'].iloc[0])} for no skill, so it "
        + ("ranks alert days better than the baselines." if beats else
           "does **not** rank alert days better than the best baseline; this must be discussed honestly."),
        f"Its F1 is {_f(b['f1'])} against {_f(bb['f1'])} for {NAMES[best_base].lower()}, with precision "
        f"{_f(b['precision'])} and recall {_f(b['recall'])} on average at the stored cut-off; the 0.50 "
        f"precision target was met in {prec_ok} of {len(rows)} test folds."
        + ("" if b["f1"] >= bb["f1"] else
           f" So at the stored cut-off it does not beat {NAMES[best_base].lower()} on F1: it trades precision "
           "for recall, which is the choice made in BU-04 (a missed alert costs more than a false alarm)."),
        f"The test folds hold {alert_days} alert days, and the F1 of the chosen model moves from {_f(f1_min)} to "
        f"{_f(f1_max)} between folds: with so few events, one heat wave more or less changes the score a lot, "
        f"so differences of a few hundredths between models are not meaningful.",
        "{{TODO one sentence on reliability_B.png: are the probabilities too high, too low, or close to the diagonal?}}",
    ]
    return " ".join(s)


def holdout_sentence(h: dict | None) -> str:
    if not h:
        return "{{TODO no data after the last test year: run again once 2026 data is available}}"
    return (f"The chosen model was refitted on all data up to the last test year and scored once on "
            f"{h['holdout_start']} to {h['holdout_end']} ({h['days']} days, {h['alert_days']} alert days, "
            f"threshold {_f(h['threshold_c'])} °C), which played no part in any choice: precision "
            f"{_f(h['precision'])}, recall {_f(h['recall'])}, F1 {_f(h['f1'])} and PR-AUC {_f(h['pr_auc'])}, "
            f"against an F1 of {_f(h['persistence_f1'])} for persistence on the same days "
            f"(`reports/holdout_B.csv`)."
            + (" The year is not complete yet, so this is an indication, not a verdict."
               if not h["holdout_end"].endswith("12-31") else ""))


def importance_reading(imp: pd.DataFrame) -> str:
    top = imp.head(3)
    parts = [f"`{r.feature}` ({_f(r.importance, 3)})" for r in top.itertuples()]
    rest = imp.iloc[3:]
    weak = rest[rest["importance"] <= rest["std"]]["feature"].tolist()
    s = (f"*Draft reading.* The three features whose shuffling hurts PR-AUC most are {', '.join(parts)}.")
    if weak:
        s += (f" {len(weak)} of the other features have an effect no larger than the noise between repeats "
              f"(for example `{weak[0]}`), so their order should not be over-read.")
    return s


def count_tests() -> str:
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], capture_output=True,
                             text=True, timeout=300).stdout
        m = re.search(r"(\d+) tests? collected", out)
        return m.group(1) if m else "{{TODO n tests}}"
    except (OSError, subprocess.SubprocessError):
        return "{{TODO n tests}}"


def build_values(reports: Path, models: Path) -> dict:
    summary = json.loads((reports / "train_B_summary.json").read_text())
    meta = json.loads((models / "model_B_meta.json").read_text())
    table = pd.read_csv(reports / "table_B.csv")
    per_fold = pd.read_csv(reports / "metrics_B_by_fold.csv")
    imp = pd.read_csv(reports / "feature_importance_B.csv")
    best_family = next(f for f, c in summary["best_per_family"].items() if c == summary["best_model"])
    folds = pd.DataFrame(summary["folds"])
    test_years = sorted(folds["test_year"].tolist()) if "test_year" in folds else []
    h = summary.get("holdout")
    v = {
        "alert_threshold_c": _f(meta["alert_threshold_c"]),
        "fold_threshold_min": _f(folds["threshold_c"].min()),
        "fold_threshold_max": _f(folds["threshold_c"].max()),
        "no_skill_pr_auc": _f(table["no_skill_pr_auc"].iloc[0]),
        "n_folds": str(len(folds)),
        "test_years": ", ".join(map(str, test_years)) if test_years else "{{TODO test years}}",
        "holdout_year": h["holdout_start"][:4] if h else "2026",
        "mlflow_run_id": meta.get("mlflow_run_id") or "{{TODO run with MLflow}}",
        "table_B": table_b_markdown(table),
        "results_reading": results_reading(table, per_fold, best_family),
        "holdout_sentence": holdout_sentence(h),
        "decision_cutoff": _f(meta["decision_cutoff"], 3),
        "cutoff_rule": meta["cutoff_rule"],
        "best_model": f"{NAMES[best_family]} (`{summary['best_model']}`)",
        "importance_reading": importance_reading(imp),
        "n_tests": count_tests(),
    }
    gap = reports / "source_gap.csv"
    if gap.exists():
        from src.source_gap import verdict

        g = pd.read_csv(gap)
        v["source_gap_tmax"] = _f(g.set_index("variable").loc["tmax", "mean_abs_diff"])
        v["source_gap_verdict"] = verdict(g)
    else:
        v["source_gap_tmax"] = "{{TODO run python -m src.source_gap}}"
        v["source_gap_verdict"] = ""
    if summary.get("provisional"):
        v["results_reading"] = "**PROVISIONAL RUN: do not report.** " + v["results_reading"]
    return v


def render(template: str, values: dict) -> str:
    head, sep, body = template.partition("\n---\n")
    stamp = "> Generated by `python -m src.report_b` on " + f"{datetime.now():%Y-%m-%d %H:%M}. Edit RP-04_template.md, not this file.\n"
    head = re.sub(r"(?ms)^> Template\..*?(?=\n\n|\Z)", stamp, head)
    out = head + sep + body
    for k, val in values.items():
        out = out.replace("{{" + k + "}}", str(val))
    return out


def _main():
    p = argparse.ArgumentParser()
    p.add_argument("--reports", default="reports")
    p.add_argument("--models", default="models")
    p.add_argument("--template", default="docs/report/RP-04_template.md")
    p.add_argument("--out", default="docs/report/RP-04_chaima.md")
    args = p.parse_args()
    values = build_values(Path(args.reports), Path(args.models))
    text = render(Path(args.template).read_text(encoding="utf-8"), values)
    Path(args.out).write_text(text, encoding="utf-8")
    todos = sorted(set(re.findall(r"\{\{TODO[^}]*\}\}", text)))
    print(f"Wrote {args.out}. Still to fill by hand ({len(todos)}):")
    for t in todos:
        print("  ", t)


if __name__ == "__main__":
    _main()
