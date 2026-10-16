import numpy as np
import pandas as pd
from conftest import make_ohlcv

from bist_harness.backtest.engine import BacktestConfig
from bist_harness.backtest.variants import (
    build_signal_frame,
    generate_strategy_variants,
    preview_strategies,
    variant_masks,
)
from bist_harness.indicators.registry import calculate_indicators


def synthetic_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n // 4)
    rows = []
    for t in "ABCD":
        rows.append(pd.DataFrame({
            "date": dates, "ticker": t,
            "rsi": rng.uniform(10, 90, len(dates)),
            "bb_pct_b": rng.uniform(-0.2, 1.2, len(dates)),
            "kama_state": rng.choice(["rising", "flattening", "falling"], len(dates)),
            "kama_distance": rng.normal(0, 0.05, len(dates)),
            "st_flip": rng.choice([0, 0, 0, 1, -1], len(dates)),
            "st_state": rng.choice(["bullish", "bearish"], len(dates)),
            "peer_rank_pct_20d": rng.uniform(0, 1, len(dates)),
            "peer_median_ret_20d": rng.normal(0.01, 0.03, len(dates)),
            "lag_score_20d": rng.normal(0, 0.05, len(dates)),
            "includes_self": False,
            "fundamental_score": rng.normal(0, 1, len(dates)) if t != "D" else np.nan,
            "macro_hard_risk": rng.random(len(dates)) < 0.2,
        }))
    return pd.concat(rows, ignore_index=True)


def test_variants_are_nested_from_b():
    f = synthetic_frame()
    m = variant_masks(f)
    for inner, outer in (("C", "B"), ("D", "C"), ("E", "D")):
        assert not (m[inner] & ~m[outer]).any(), (inner, outer)
    assert m["A"].sum() > 0 and m["B"].sum() > m["C"].sum() > m["D"].sum()


def test_missing_fundamentals_produce_no_c_signals():
    f = synthetic_frame()
    m = variant_masks(f)
    assert not (m["C"] & (f["ticker"] == "D")).any()


def test_macro_hard_risk_blocks_d():
    f = synthetic_frame()
    m = variant_masks(f)
    assert not (m["D"] & f["macro_hard_risk"]).any()


def test_variant_e_is_forward_only():
    variants = generate_strategy_variants()
    assert [v.historical for v in variants.values()] == [True, True, True, True, False]
    assert variants["E"].label == "Full Contextual"


def test_build_signal_frame_and_preview():
    prices = {t: make_ohlcv(260, seed=i) for i, t in enumerate("AB")}
    for p in prices.values():
        p.index = pd.bdate_range("2025-01-02", periods=260, name="date")
    indicators = {t: calculate_indicators(p, include_sr=False) for t, p in prices.items()}
    sector = pd.DataFrame([{"date": d, "ticker": t, "lag_score_20d": -0.05,
                            "peer_rank_pct_20d": 0.1, "peer_median_ret_20d": 0.02,
                            "includes_self": False}
                           for t in "AB" for d in prices[t].index])
    fund = pd.DataFrame([{"date": d, "ticker": "A", "fundamental_score": 0.5}
                         for d in prices["A"].index])
    macro = pd.Series(False, index=prices["A"].index)
    frame = build_signal_frame(indicators, sector, fund, macro)
    assert {"rsi", "lag_score_20d", "fundamental_score", "macro_hard_risk"} <= set(frame.columns)
    assert frame.loc[frame.ticker == "B", "fundamental_score"].isna().all()

    table = preview_strategies(frame, prices, (prices["A"].index[30], prices["A"].index[-1]),
                               config=BacktestConfig(stop_atr_mult=None))
    t = table.set_index("variant")
    assert t.loc["E", "status"] == "forward_preview_only"
    assert (t.loc[list("ABCD"), "status"] == "descriptive_backtest").all()
    for col in ("cumulative_return", "sharpe", "max_drawdown", "few_trades_flag"):
        assert t.loc[list("ABCD"), col].notna().all(), col
    assert t.loc["C", "n_signals"] <= t.loc["B", "n_signals"]


def test_preview_restricts_tickers():
    dates = pd.bdate_range("2025-01-02", periods=100, name="date")
    prices = {}
    for i, t in enumerate("ABCD"):
        prices[t] = make_ohlcv(100, seed=i)
        prices[t].index = dates
    frame = synthetic_frame()
    frame = frame[frame.date.isin(dates)]
    variants = generate_strategy_variants()
    entries = variants["A"].entry(frame)
    assert set(entries["ticker"]) > {"A"}  # other tickers would trade without the filter
    table = preview_strategies(frame, prices, (dates[0], dates[-1]), tickers=["A"],
                               variants={"A": variants["A"]})
    row = table.iloc[0]
    assert row["n_signals"] == (entries["ticker"] == "A").sum()
