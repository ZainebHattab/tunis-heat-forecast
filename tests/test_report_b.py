"""RP-04: the report generator fills every number from the result files."""

import re
from pathlib import Path

from src import report_b
from src.data.synthetic import synthetic_daily
from src.splits import walk_forward_splits
from src.train_b import Candidate, run_experiment


def test_report_is_filled_from_result_files(tmp_path, monkeypatch):
    df = synthetic_daily("2017-01-01", "2026-06-30")
    cands = [Candidate("logreg", "logreg_C1.0_balanced", {"C": 1.0, "class_weight": "balanced"})]
    run_experiment(df, splits=list(walk_forward_splits(df)), candidates=cands,
                   out_dir=tmp_path / "reports", models_dir=tmp_path / "models", use_mlflow=False)
    monkeypatch.setattr(report_b, "count_tests", lambda: "99")
    values = report_b.build_values(tmp_path / "reports", tmp_path / "models")
    template = Path("docs/report/RP-04_template.md").read_text(encoding="utf-8")
    text = report_b.render(template, values)
    left = set(re.findall(r"\{\{[^}]*\}\}", text))
    assert all(t.startswith("{{TODO") for t in left), left  # only the hand-filled values remain
    assert "| Logistic regression |" in text and "| Persistence |" in text
    assert "2026-01-01" in text  # held-out year sentence
    assert "99 tests" in text
