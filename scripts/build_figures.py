"""Build report figures into reports/figures/ from committed report tables and frozen data.

    python scripts/build_figures.py
"""

from __future__ import annotations

import pandas as pd

from bist_harness.data.market import get_index_history
from bist_harness.reporting.figures import grouped_bars, line_chart
from bist_harness.reporting.tables import read_md_table
from bist_harness.settings import PROJECT_ROOT

R = PROJECT_ROOT / "reports"
F = R / "figures"


def backtest_equity() -> None:
    eq = pd.read_csv(R / "data" / "equity_common_window.csv", index_col=0, parse_dates=True)
    xu = get_index_history("XU100")["adj_close"].reindex(eq.index).ffill()
    series = {"A technical": eq["A"], "B + sector": eq["B"], "C/D + fundamentals (+macro)":
              eq["C"], "XU100": xu / xu.iloc[0]}
    line_chart(series, "Equity, common window (14 tickers, 2025-01-02 to freeze)",
               "growth of 1 TRY", F / "backtest_equity_common.png", neutral={"XU100"})


def scenario1() -> None:
    path = R / "scenario1_sector_catchup.md"
    rows = []
    for period in ("Train", "Validation", "Test"):
        t = read_md_table(path, f"## {period}", "### Main")
        t = t[t["lookback"] == 20].set_index("horizon")["mean"]
        rows.append(t.rename(period))
    df = pd.concat(rows, axis=1).reset_index()
    df["horizon"] = df["horizon"].map(lambda h: f"{h} sessions")
    grouped_bars(df, "horizon", ["Train", "Validation", "Test"],
                 "Laggard catch-up: mean forward return vs peers (20-day lookback)",
                 "mean relative return", F / "scenario1_catchup.png")


def scenario3() -> None:
    path = R / "scenario3_technical_reversals.md"
    raw = read_md_table(path, "## Test", "### Main")
    adj = read_md_table(path, "### Test (adjusted)")
    key = ["hypothesis", "horizon"]
    m = raw[key + ["mean"]].merge(adj[key + ["mean"]], on=key, suffixes=("_raw", "_adj"))
    m = m[m["horizon"] == 5]
    m = m.rename(columns={"mean_raw": "raw strength", "mean_adj": "market-adjusted"})
    grouped_bars(m, "hypothesis", ["raw strength", "market-adjusted"],
                 "Reversal events, test window, 5-session strength: raw vs XU100-adjusted",
                 "mean strength", F / "scenario3_raw_vs_adjusted.png")


def scenario4() -> None:
    t = read_md_table(R / "scenario4_fundamental_reaction.md", "## Test",
                      "### Car By Revenue Tercile")
    t = t[t["measure"].isin(["car_xu100_20d", "car_sector_20d"])]
    df = t.pivot(index="revenue_tercile", columns="measure", values="mean").reindex(
        ["low", "mid", "high"]).reset_index()
    df = df.rename(columns={"car_xu100_20d": "CAR vs XU100", "car_sector_20d":
                            "CAR vs sector"})
    grouped_bars(df, "revenue_tercile", ["CAR vs XU100", "CAR vs sector"],
                 "20-session post-disclosure CAR by YTD revenue-growth tercile (TMS 29)",
                 "mean CAR", F / "scenario4_car_by_tercile.png")


def macro() -> None:
    t = read_md_table(R / "macro_context_integration.md",
                      "## Monthly timeline (values known at each month end)")
    t["date"] = pd.to_datetime(t["date"])
    t = t.set_index("date")
    line_chart({"TCMB policy rate": t["policy_rate"],
                "CPI YoY (latest public)": t["cpi_yoy_latest_public"]},
               "Policy rate and inflation known at each month end", "percent",
               F / "macro_policy_vs_cpi.png")


def experiments() -> None:
    path = R / "experiments" / "summary.csv"
    if not path.exists():
        return
    s = pd.read_csv(path)
    metrics = {"numerical_hallucination_rate": "numeric hallucination",
               "unsupported_conclusion_rate": "unsupported conclusion",
               "invalid_tool_call_rate": "invalid tool call"}
    df = s[["version", *metrics]].rename(columns=metrics)
    grouped_bars(df, "version", list(metrics.values()),
                 "Harness experiments A-E: error rates (lower is better)", "rate",
                 F / "experiments_error_rates.png")
    df2 = s[["version", "evidence_completeness", "reproducibility"]].rename(
        columns={"evidence_completeness": "evidence completeness",
                 "reproducibility": "reproducibility"})
    grouped_bars(df2, "version", ["evidence completeness", "reproducibility"],
                 "Harness experiments A-E: completeness and reproducibility (higher is better)",
                 "share", F / "experiments_quality.png")


if __name__ == "__main__":
    for fn in (backtest_equity, scenario1, scenario3, scenario4, macro, experiments):
        try:
            fn()
            print("ok", fn.__name__)
        except (FileNotFoundError, KeyError) as exc:
            print("skip", fn.__name__, exc)
