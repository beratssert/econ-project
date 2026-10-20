"""Backtest suite for the report: common-window variant comparison, long-window baselines,
period and walk-forward breakdowns, and execution/cost sensitivity.

Every run uses the same engine, costs and data-quality rules (assignment section 29).
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from bist_harness.backtest.engine import BacktestConfig, run_backtest
from bist_harness.backtest.performance import calculate_performance, equal_weight_buy_and_hold
from bist_harness.backtest.splits import standard_windows, walk_forward
from bist_harness.backtest.variants import generate_strategy_variants
from bist_harness.settings import CostModel

PERF_COLS = ["cumulative_return", "annualized_return", "annualized_vol", "sharpe",
             "max_drawdown", "n_trades", "win_rate", "avg_trade_net", "few_trades_flag",
             "xu100_return", "excess_vs_xu100", "buy_and_hold_return",
             "excess_vs_buy_and_hold"]


def _window(frame, prices, lo, hi, tickers):
    f = frame[(frame["date"] >= lo) & (frame["date"] <= hi) & frame["ticker"].isin(tickers)]
    p = {t: prices[t].loc[lo:hi] for t in tickers if t in prices}
    sessions = pd.DatetimeIndex(sorted(set().union(*[x.index for x in p.values()])))
    return f, p, sessions


def run_variant(frame, prices, variant, window, tickers, benchmark, rf=0.0,
                config: BacktestConfig | None = None):
    """Backtest one variant on one window; returns (performance dict, result)."""
    spec = generate_strategy_variants()[variant]
    lo, hi = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    f, p, sessions = _window(frame, prices, lo, hi, tickers)
    res = run_backtest(spec.entry(f), p, config, exit_signals=spec.exit(f), sessions=sessions)
    bh = equal_weight_buy_and_hold({t: x["adj_close"] for t, x in p.items()}, lo, hi)
    perf = calculate_performance(res, benchmark, rf, bh)
    perf.update({"variant": variant, "label": spec.label, "start": lo.date().isoformat(),
                 "end": hi.date().isoformat(), "n_signals": res.n_signals,
                 "n_tickers": len(p)})
    return perf, res


def variant_comparison(frame, prices, window, tickers, benchmark, rf=0.0):
    rows, curves = [], {}
    for name, spec in generate_strategy_variants().items():
        if not spec.historical:
            rows.append({"variant": name, "label": spec.label,
                         "status": "forward_preview_only (not backtestable)"})
            continue
        perf, res = run_variant(frame, prices, name, window, tickers, benchmark, rf)
        perf["status"] = "descriptive_backtest"
        rows.append(perf)
        curves[name] = res.equity
    return pd.DataFrame(rows), curves


def period_breakdown(frame, prices, variants, tickers, benchmark, rf=0.0):
    rows = []
    for period, (lo, hi) in standard_windows().items():
        for v in variants:
            perf, _ = run_variant(frame, prices, v, (lo, hi), tickers, benchmark, rf)
            rows.append({"period": period, **perf})
    return pd.DataFrame(rows)


def walk_forward_breakdown(frame, prices, variants, tickers, benchmark, rf=0.0,
                           sessions=None):
    """Rules are fixed (no fitting), so each walk-forward test segment is an out-of-sample
    evaluation of the same rule; the spread across segments shows stability."""
    sessions = sessions if sessions is not None else frame["date"].drop_duplicates()
    rows = []
    for split in walk_forward(pd.DatetimeIndex(sessions)):
        for v in variants:
            perf, _ = run_variant(frame, prices, v, split.test, tickers, benchmark, rf)
            rows.append({"segment": split.name, **perf})
    return pd.DataFrame(rows)


def sensitivity(frame, prices, variants, window, tickers, benchmark, rf=0.0):
    base = BacktestConfig()
    configs = {
        "baseline (t+1 open, 0.5% round trip)": base,
        "t+1 close execution": replace(base, execution="close"),
        "costs x0": replace(base, costs=CostModel(0.0, 0.0)),
        "costs x2": replace(base, costs=CostModel(0.003, 0.002)),
    }
    rows = []
    for name, cfg in configs.items():
        for v in variants:
            perf, _ = run_variant(frame, prices, v, window, tickers, benchmark, rf, cfg)
            rows.append({"scenario": name, **perf})
    return pd.DataFrame(rows)
