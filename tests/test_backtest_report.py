import numpy as np
import pandas as pd
import pytest
from conftest import make_ohlcv

from bist_harness.backtest.report import (
    period_breakdown,
    run_variant,
    sensitivity,
    variant_comparison,
    walk_forward_breakdown,
)
from bist_harness.backtest.variants import build_signal_frame
from bist_harness.indicators.registry import calculate_indicators


@pytest.fixture(scope="module")
def setup():
    dates = pd.bdate_range("2023-06-01", "2025-06-30", name="date")
    prices = {}
    for i, t in enumerate("ABCD"):
        df = make_ohlcv(len(dates), seed=40 + i)
        df.index = dates
        prices[t] = df
    ind = {t: calculate_indicators(p, include_sr=False) for t, p in prices.items()}
    sector = pd.DataFrame([{"date": d, "ticker": t, "lag_score_20d": -0.05,
                            "peer_rank_pct_20d": 0.1 if t == "A" else 0.5,
                            "peer_median_ret_20d": 0.02, "includes_self": False}
                           for t in prices for d in dates])
    fund = pd.DataFrame([{"date": d, "ticker": t, "fundamental_score": 0.3}
                         for t in "AB" for d in dates])
    frame = build_signal_frame(ind, sector, fund, pd.Series(False, index=dates))
    bench = make_ohlcv(len(dates), seed=1)["close"]
    bench.index = dates
    return frame, prices, bench, dates


def test_variant_comparison_marks_e_preview(setup):
    frame, prices, bench, dates = setup
    table, curves = variant_comparison(frame, prices, (dates[30], dates[-1]), list("ABCD"),
                                       bench)
    t = table.set_index("variant")
    assert t.loc["E", "status"].startswith("forward_preview_only")
    assert set(curves) == set("ABCD")
    assert t.loc["C", "n_signals"] <= t.loc["B", "n_signals"]
    assert {"sharpe", "max_drawdown", "excess_vs_xu100", "excess_vs_buy_and_hold"} <= set(t.columns)


def test_run_variant_restricts_window(setup):
    frame, prices, bench, dates = setup
    perf, res = run_variant(frame, prices, "A", (dates[100], dates[200]), ["A", "B"], bench)
    assert res.equity.index.min() >= dates[100] and res.equity.index.max() <= dates[200]
    assert perf["n_tickers"] == 2


def test_breakdowns_and_sensitivity(setup):
    frame, prices, bench, dates = setup
    periods = period_breakdown(frame, prices, ["A"], list("ABCD"), bench)
    assert set(periods["period"]) >= {"validation", "test"}
    wf = walk_forward_breakdown(frame, prices, ["A"], list("ABCD"), bench, sessions=dates)
    assert len(wf) >= 1 and "segment" in wf
    sens = sensitivity(frame, prices, ["A"], (dates[0], dates[-1]), list("ABCD"), bench)
    by = sens.set_index("scenario")["cumulative_return"]
    assert by["costs x0"] >= by["baseline (t+1 open, 0.5% round trip)"] >= by["costs x2"] - 1e-12
    assert np.isfinite(by["t+1 close execution"])
