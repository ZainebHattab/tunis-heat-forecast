"""Exploratory analysis of the Tunis daily data (DU-04, owner: Chaima).

Run after the pull notebook::

    python -m src.eda                       # reads data/tunis_daily.parquet
    python -m src.eda --city tunis --out reports

Writes to ``reports/figures``: annual_cycle.png, yearly_trend.png, tmax_distribution.png,
quality_check.png, and ``reports/data_quality.csv`` plus ``reports/eda_summary.json``
(the numbers to quote in docs/02_data_understanding.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Physical sanity ranges for Tunis (outside = suspicious, to inspect, not auto-deleted)
RANGES = {
    "tmax": (-5, 50),
    "tmin": (-10, 40),
    "humidity_mean": (0, 100),
    "wind_max": (0, 150),
    "pressure_mean": (950, 1050),
    "cloud_mean": (0, 100),
    "precip_sum": (0, 300),
}

INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#c2410c"
BLUE = "#2563eb"


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", alpha=0.25)


def quality_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per check: missing values, duplicates, calendar gaps, n_hours, out-of-range."""
    rows = []
    for col in df.columns:
        rows.append({"check": "missing values", "column": col, "count": int(df[col].isna().sum())})
    rows.append({"check": "duplicated dates", "column": "date", "count": int(df["date"].duplicated().sum())})
    calendar = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    rows.append({"check": "missing days in calendar", "column": "date",
                 "count": int(len(calendar.difference(df["date"])))})
    rows.append({"check": "n_hours != 24", "column": "n_hours", "count": int((df["n_hours"] != 24).sum())})
    for col, (lo, hi) in RANGES.items():
        if col in df:
            rows.append({"check": f"outside [{lo}, {hi}]", "column": col,
                         "count": int(((df[col] < lo) | (df[col] > hi)).sum())})
    return pd.DataFrame(rows)


def run_eda(df: pd.DataFrame, out_dir: str | Path = "reports") -> dict:
    out = Path(out_dir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = df.sort_values("date").reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["doy"] = df["date"].dt.dayofyear
    df["year"] = df["date"].dt.year

    # 1. Annual cycle: mean and 10-90% band of Tmax per day of year
    g = df.groupby("doy")["tmax"]
    cyc = pd.DataFrame({"mean": g.mean(), "p10": g.quantile(0.1), "p90": g.quantile(0.9)})
    cyc = cyc.rolling(15, center=True, min_periods=1).mean()
    p95 = float(df["tmax"].quantile(0.95))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.fill_between(cyc.index, cyc["p10"], cyc["p90"], color=BLUE, alpha=0.15, label="10th–90th percentile")
    ax.plot(cyc.index, cyc["mean"], color=BLUE, lw=2, label="Mean Tmax")
    ax.axhline(p95, color=ACCENT, ls="--", lw=1.2, label=f"95th percentile, all days ({p95:.1f} °C)")
    _style(ax, "Annual cycle of daily maximum temperature, Tunis", "Day of year", "Tmax (°C)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "annual_cycle.png", dpi=150)
    plt.close(fig)

    # 2. Yearly trend: annual mean Tmax and number of days above the overall p95
    full_years = df.groupby("year")["date"].count()
    full_years = full_years[full_years >= 360].index
    yr = df[df["year"].isin(full_years)].groupby("year").agg(
        tmax_mean=("tmax", "mean"), hot_days=("tmax", lambda s: int((s >= p95).sum()))
    )
    slope = float(np.polyfit(yr.index, yr["tmax_mean"], 1)[0]) if len(yr) >= 2 else float("nan")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(yr.index, yr["tmax_mean"], marker="o", color=BLUE)
    _style(a1, f"Annual mean Tmax (trend {slope:+.2f} °C/year)", "Year", "°C")
    a2.bar(yr.index, yr["hot_days"], color=ACCENT)
    _style(a2, f"Days with Tmax ≥ {p95:.1f} °C per year", "Year", "days")
    fig.tight_layout()
    fig.savefig(fig_dir / "yearly_trend.png", dpi=150)
    plt.close(fig)

    # 3. Tmax distribution, all year and summer only
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.arange(np.floor(df["tmax"].min()), np.ceil(df["tmax"].max()) + 1, 1)
    ax.hist(df["tmax"], bins=bins, color=BLUE, alpha=0.6, label="All days")
    summer = df[df["date"].dt.month.isin([6, 7, 8])]
    ax.hist(summer["tmax"], bins=bins, color=ACCENT, alpha=0.6, label="June–August")
    ax.axvline(p95, color=INK, ls="--", lw=1.2, label=f"95th percentile ({p95:.1f} °C)")
    _style(ax, "Distribution of daily Tmax", "Tmax (°C)", "days")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "tmax_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Quality check: n_hours per day and missing values per column
    q = quality_table(df.drop(columns=["doy", "year"]))
    q.to_csv(out / "data_quality.csv", index=False)
    miss = q[q["check"] == "missing values"].set_index("column")["count"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(df["date"], df["n_hours"], color=BLUE, lw=0.8)
    a1.set_ylim(0, 26)
    _style(a1, "Valid hours per day (24 expected)", None, "hours")
    a2.barh(miss.index, miss.values, color=MUTED)
    _style(a2, "Missing values per column", "count", None)
    fig.tight_layout()
    fig.savefig(fig_dir / "quality_check.png", dpi=150)
    plt.close(fig)

    # Numbers for the findings bullets
    hottest = df.loc[df["tmax"].idxmax()]
    summary = {
        "first_date": str(df["date"].min().date()),
        "last_date": str(df["date"].max().date()),
        "n_days": int(len(df)),
        "tmax_mean": round(float(df["tmax"].mean()), 2),
        "tmax_p95_all_days": round(p95, 2),
        "share_days_ge_p95_in_jun_sep": round(
            float(df.loc[df["tmax"] >= p95, "date"].dt.month.between(6, 9).mean()), 3
        ),
        "coldest_month_mean_tmax": round(float(df.groupby(df["date"].dt.month)["tmax"].mean().min()), 2),
        "hottest_month_mean_tmax": round(float(df.groupby(df["date"].dt.month)["tmax"].mean().max()), 2),
        "trend_c_per_year": round(slope, 3),
        "hottest_day": str(hottest["date"].date()),
        "hottest_day_tmax": round(float(hottest["tmax"]), 1),
        "lag1_autocorr_tmax_anomaly": round(
            float((df["tmax"] - df.groupby("doy")["tmax"].transform("mean")).autocorr(1)), 3
        ),
        "quality_issues": {f"{r.check} [{r.column}]": r.count for r in q.itertuples() if r.count > 0},
    }
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    (out / "eda_findings_draft.md").write_text(findings_draft(summary), encoding="utf-8")
    return summary


def findings_draft(s: dict) -> str:
    """Five draft bullets for docs/02_data_understanding.md, built from eda_summary.json.

    The numbers are exact; the wording is a draft to check against the figures.
    """
    issues = s["quality_issues"]
    issue_txt = ("No missing values, duplicated dates, calendar gaps or days with n_hours != 24"
                 if not issues else "; ".join(f"{k}: {v}" for k, v in issues.items()))
    return "\n".join([
        f"<!-- Draft from python -m src.eda ({s['first_date']} to {s['last_date']}, {s['n_days']} days). "
        "Check each bullet against the figures before pasting. -->",
        f"1. **Annual cycle.** Mean daily Tmax goes from {s['coldest_month_mean_tmax']} °C in the coldest month to "
        f"{s['hottest_month_mean_tmax']} °C in the hottest (`annual_cycle.png`); the climatology (DP-01) "
        "removes this cycle so the models learn the anomaly.",
        f"2. **Trend.** A straight line through the annual means changes by {s['trend_c_per_year']:+.3f} °C per year "
        "(`yearly_trend.png`). With under ten years this is not a climate trend, but it is a reason to train on an "
        "expanding window and to watch the bias on the latest test year.",
        f"3. **Tmax distribution and the alert threshold.** The 95th percentile of all days is "
        f"{s['tmax_p95_all_days']} °C and {s['share_days_ge_p95_in_jun_sep']:.0%} of the days above it fall between "
        "June and September (`tmax_distribution.png`): Target B is essentially a summer problem.",
        f"4. **Data quality.** {issue_txt} (`quality_check.png`, `reports/data_quality.csv`).",
        f"5. **Persistence and extremes.** Day-to-day anomalies are strongly linked (lag-1 autocorrelation "
        f"{s['lag1_autocorr_tmax_anomaly']}), which is why persistence is a strong baseline. The hottest day in the "
        f"data is {s['hottest_day']} at {s['hottest_day_tmax']} °C.",
        "",
    ])


def _main():
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="tunis")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="reports")
    args = p.parse_args()
    from src.data.fetch import load_daily

    summary = run_eda(load_daily(args.city, args.data), args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _main()
