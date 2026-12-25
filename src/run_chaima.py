"""Run all of Chaima's real-data steps in order, with one command (works on Windows too).

    python -m src.run_chaima              # uses data/tunis_daily.parquet if it exists
    python -m src.run_chaima --refresh    # downloads the data again first

Steps: pull data (DU-01) -> EDA + findings draft (DU-04) -> archive vs forecast gap (DU-05)
-> thresholds per fold (DP-05) -> Target B baselines (MD-03) -> Target B models, cut-off,
saved model, evaluation, importance, held-out year (MD-07 to MD-11, EV-02, EV-04)
-> report sections filled with the numbers (RP-04) -> tests.
Stops at the first failing step and says which one.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path


def step(name: str, args: list[str]) -> None:
    print(f"\n{'=' * 70}\n>>> {name}\n{'=' * 70}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, *args])
    if r.returncode != 0:
        sys.exit(f"\nFAILED at step: {name} (exit code {r.returncode}). Fix it and run again.")
    print(f"--- {name}: OK in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true", help="download the data again")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--skip-gap", action="store_true", help="skip the forecast-API comparison (needs internet)")
    args = p.parse_args()

    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    data = Path("data/tunis_daily.parquet")
    if args.refresh or not data.exists():
        yesterday = (date.today() - timedelta(days=1)).isoformat()
        step("DU-01 pull Tunis data from Open-Meteo",
             ["-m", "src.data.fetch", "--city", "tunis", "--start", "2017-01-01", "--end", yesterday])
    else:
        print(f"Using existing {data} (pass --refresh to download again)")

    step("DU-04 exploration figures and findings draft", ["-m", "src.eda"])
    if not args.skip_gap:
        step("DU-05 archive vs forecast gap", ["-m", "src.source_gap", "--days", "30"])
    step("DP-05 alert threshold per fold", ["-m", "src.threshold"])
    step("MD-03 Target B baselines", ["-m", "src.baselines_b"])
    step("MD-07..MD-11, EV-02, EV-04 Target B models",
         ["-m", "src.train_b", *(["--no-mlflow"] if args.no_mlflow else [])])
    step("RP-04 fill the report sections", ["-m", "src.report_b"])
    step("Tests", ["-m", "pytest", "-q"])

    print("""
All steps passed. Now:
  1. Read reports/eda_findings_draft.md and paste the 5 bullets into docs/02_data_understanding.md.
  2. Copy the D6 verdict printed above into docs/02_data_understanding.md and the Decisions sheet.
  3. Read docs/report/RP-04_chaima.md; fix the {{TODO ...}} lines it listed.
  4. Copy reports/table_B.csv into the Models & Metrics sheet (table B).
  5. Commit docs/ and reports/*.csv (not data/, not mlruns/), then open the PR.
""")


if __name__ == "__main__":
    main()
