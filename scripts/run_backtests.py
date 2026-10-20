"""Backtest and benchmark report (assignment section 36).

    python scripts/run_backtests.py     # writes reports/backtest_results.md + reports/data/*.csv
"""

from __future__ import annotations

import pandas as pd

from bist_harness.backtest.performance import daily_rf_from_policy
from bist_harness.backtest.report import (
    PERF_COLS,
    period_breakdown,
    sensitivity,
    variant_comparison,
    walk_forward_breakdown,
)
from bist_harness.settings import DATA_FREEZE_DATE, PROJECT_ROOT
from bist_harness.tools.context import load_tool_context
from bist_harness.tools.service import ToolService

TEAM = "Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620"
COMMON = ("2025-01-02", DATA_FREEZE_DATE.isoformat())
LONG = ("2020-01-02", DATA_FREEZE_DATE.isoformat())


def md(df: pd.DataFrame, cols: list[str]) -> str:
    view = df[[c for c in cols if c in df.columns]].copy()
    for c in view.columns:
        if pd.api.types.is_float_dtype(view[c]):
            view[c] = view[c].round(4)
    return view.to_markdown(index=False)


def main() -> None:
    ctx = load_tool_context()
    service = ToolService(ctx)
    frame = service._frame()
    ds = ctx.dataset
    prices = ds.prices
    bench = ds.benchmark["adj_close"]
    policy = ctx.macro_observations["policy_rate"]
    rf = daily_rf_from_policy(policy.set_index("available_from")["value"], ds.calendar.index)
    priority = ctx.priority_tickers
    universe = [t for t in ds.universe_tickers if t in prices]

    common, curves = variant_comparison(frame, prices, COMMON, priority, bench, rf)
    long_ab, long_curves = variant_comparison(frame, prices, LONG, universe, bench, rf)
    long_ab = long_ab[long_ab["variant"].isin(["A", "B"])]
    periods = period_breakdown(frame, prices, ["A", "B"], universe, bench, rf)
    wf = walk_forward_breakdown(frame, prices, ["A", "B"], universe, bench, rf,
                                sessions=ds.calendar.index)
    sens = sensitivity(frame, prices, ["A", "B"], LONG, universe, bench, rf)

    data_dir = PROJECT_ROOT / "reports" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curves).to_csv(data_dir / "equity_common_window.csv")
    pd.DataFrame({k: v for k, v in long_curves.items() if k in "AB"}).to_csv(
        data_dir / "equity_long_window.csv")
    for name, df in {"backtest_common": common, "backtest_long": long_ab,
                     "backtest_periods": periods, "backtest_walk_forward": wf,
                     "backtest_sensitivity": sens}.items():
        df.to_csv(data_dir / f"{name}.csv", index=False)

    head = ["variant", "label", "status", "n_tickers", "n_signals"] + PERF_COLS
    lines = [
        "# Backtesting results and benchmark comparisons", "", f"Team: {TEAM}", "",
        "Educational backtests only; historical evidence is not a guarantee of future returns "
        "and not investment advice.", "",
        "## Rules", "",
        "Signal at the close of t, execution at the next open; long/flat; commission 0.15% + "
        "slippage 0.10% per side (0.5% round trip); exit at the first of 5-session holding "
        "period, strategy exit signal (bearish Supertrend flip or close above the upper "
        "Bollinger band) or stop at entry - 2xATR(14); equal weight, at most 5 positions; "
        "limit-up buys skipped, limit-down sells deferred. Sharpe uses the TCMB policy rate as "
        "risk-free rate. Benchmarks: XU100 and an equal-weight buy-and-hold of the same "
        "tickers.", "",
        "Variants: A technical; B = technical outside sector leaders + sector catch-up "
        "candidates; C = B with non-negative point-in-time fundamental change score; D = C "
        "without macro hard-risk (USD/TRY 20-day change > 5%); E = D + verified news/speech "
        "context (forward preview only).", "",
        "## A-D on the common window (14 priority tickers, 2025-01-02 to freeze)", "",
        "Descriptive comparison: the number of trades is small, so no statistical superiority "
        "claim is made.", "",
        md(common, head), "",
        "## A and B on the long window (30-stock universe, 2020-01-02 to freeze)", "",
        md(long_ab, head), "",
        "## By research period (train 2020-23, validation 2024, test 2025-)", "",
        md(periods, ["period", "variant", "n_signals"] + PERF_COLS), "",
        "## Walk-forward test segments (6 months each; rules are fixed, not fitted)", "",
        md(wf, ["segment", "variant", "start", "end", "cumulative_return", "sharpe",
                "max_drawdown", "n_trades", "excess_vs_xu100", "excess_vs_buy_and_hold"]), "",
        "## Sensitivity: execution price and costs (long window)", "",
        md(sens, ["scenario", "variant", "cumulative_return", "sharpe", "max_drawdown",
                  "n_trades", "excess_vs_xu100"]), "",
        "Equity curves and all tables are saved as CSV under `reports/data/`.",
    ]
    out = PROJECT_ROOT / "reports" / "backtest_results.md"
    out.write_text("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
