"""Smoke tests for the EDA (DU-04) and the source-gap comparison (DU-05), on synthetic data."""

import json

from src.data.synthetic import synthetic_daily
from src.eda import quality_table, run_eda
from src.source_gap import compare_sources, verdict


def test_eda_writes_all_figures(tmp_path):
    df = synthetic_daily("2019-01-01", "2021-12-31")
    summary = run_eda(df, tmp_path)
    for name in ["annual_cycle", "yearly_trend", "tmax_distribution", "quality_check"]:
        assert (tmp_path / "figures" / f"{name}.png").stat().st_size > 10_000
    assert summary["n_days"] == len(df)
    assert json.loads((tmp_path / "eda_summary.json").read_text())["tmax_p95_all_days"] > 25


def test_quality_table_finds_problems():
    df = synthetic_daily("2020-01-01", "2020-01-31")
    df.loc[3, "tmax"] = None
    df.loc[5, "n_hours"] = 20
    df = df.drop(index=10)
    df.loc[12, "humidity_mean"] = 130
    q = quality_table(df).set_index(["check", "column"])["count"]
    assert q[("missing values", "tmax")] == 1
    assert q[("n_hours != 24", "n_hours")] == 1
    assert q[("missing days in calendar", "date")] == 1
    assert q[("outside [0, 100]", "humidity_mean")] == 1


def test_source_gap_measures_bias():
    archive = synthetic_daily("2024-06-01", "2024-06-30")
    forecast = archive.copy()
    forecast["source"] = "forecast"
    forecast["tmax"] = forecast["tmax"] + 0.3
    gap = compare_sources(archive, forecast).set_index("variable")
    assert abs(gap.loc["tmax", "mean_bias"] - 0.3) < 1e-6
    assert gap.loc["tmin", "mean_abs_diff"] == 0
    assert verdict(gap.reset_index()).startswith("Acceptable")
    forecast["tmax"] = forecast["tmax"] + 1.0
    assert verdict(compare_sources(archive, forecast)).startswith("Needs a fix")
