import numpy as np
import pandas as pd
import pytest
from conftest import make_ohlcv

from bist_harness.events.reversal import calculate_reversal_strength, detect_reversal_events
from bist_harness.research.reversal_study import (
    band_summary,
    condition_mask,
    evaluate_reversal,
    market_regimes,
    regime_breakdown,
    single_vs_combined,
)


@pytest.fixture(scope="module")
def events():
    frames = []
    for seed, ticker in ((1, "A"), (2, "B"), (3, "C")):
        df = make_ohlcv(500, seed=seed)
        ev = detect_reversal_events(df, ticker)
        frames.append(calculate_reversal_strength(df, ev))
    return pd.concat(frames, ignore_index=True)


def synthetic_events(n=200, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n)
    combo = rng.random(n) < 0.3
    strength = rng.normal(0.0, 0.02, n) + np.where(combo, 0.02, 0.0)
    return pd.DataFrame({
        "ticker": "T", "date": dates, "bar": np.arange(n) * 6, "event_type": "bb_lower_touch",
        "direction": "bullish", "strength_5d": strength, "fwd_ret_5d": strength,
        "rsi_state": np.where(combo, "local_low", "neutral"),
        "volume_regime": np.where(combo, "high", "normal"),
        "kama_state": np.where(combo, "flattening", "rising"),
        "st_state": "bullish", "cloud_position": "above",
    })


def test_band_summary_counts(events):
    table = band_summary(events, horizons=(5,))
    lower = table[table.event_type == "bb_lower_touch"].iloc[0]
    assert lower["bounces"] + lower["failures"] == lower["events"]
    assert lower["events"] <= lower["raw_events"]
    assert set(table["direction"]) <= {"bullish", "bearish", "neutral"}


def test_condition_mask():
    ev = synthetic_events(20)
    mask = condition_mask(ev, ["rsi_local_trough", "volume_high"])
    assert (mask == (ev["rsi_state"] == "local_low")).all()


def test_combined_condition_stronger():
    ev = synthetic_events(400)
    comp = single_vs_combined(ev, "bb_lower_touch",
                              ["rsi_local_trough", "volume_high", "kama_flattening"], 5,
                              n_perm=500).set_index("variant")
    assert comp.loc["combined", "mean"] > comp.loc["single_without", "mean"]
    assert comp.attrs["p_combined_vs_rest"] < 0.01
    assert comp.loc["single", "n"] == comp.loc["combined", "n"] + comp.loc["single_without", "n"]


def test_market_regimes_labels():
    close = make_ohlcv(400)["close"]
    reg = market_regimes(close).dropna()
    assert set(reg["market_trend"]) == {"rising", "falling"}
    assert set(reg["market_vol"]) <= {"high_vol", "low_vol"}


def test_regime_breakdown(events):
    reg = market_regimes(make_ohlcv(500, seed=9)["close"])
    out = regime_breakdown(events, reg, 5)
    assert set(out["regime_type"]) == {"market_trend", "market_vol"}
    assert (out["events"] >= 0).all()


def test_evaluate_reversal_covers_hypotheses(events):
    table = evaluate_reversal(events, n_boot=100)
    assert {"H3.1", "H3.2", "H3.3", "H3.5", "H3.7", "H3.9", "H3.10"} <= set(table["hypothesis"])
    assert table["n"].ge(0).all()


def test_market_adjusted_strength_removes_common_drift(events):
    from bist_harness.research.reversal_study import add_market_adjusted_strength

    idx = pd.bdate_range("2023-01-02", periods=30)
    bench = pd.Series(100 * 1.01 ** np.arange(30), index=idx)  # +1% per day drift
    ev = pd.DataFrame({"date": [idx[5], idx[6]], "direction": ["bullish", "bearish"],
                       "fwd_ret_5d": [1.01 ** 5 - 1, 1.01 ** 5 - 1]})
    out = add_market_adjusted_strength(ev, bench, horizons=(5,))
    assert out["abn_strength_5d"].abs().max() < 1e-12
    bench_full = make_ohlcv(500, seed=11)["close"]
    adj = add_market_adjusted_strength(events, bench_full)
    table = evaluate_reversal(adj, n_boot=50, measure="abn_strength")
    raw = evaluate_reversal(adj, n_boot=50)
    assert {"H3.1", "H3.2", "H3.3"} <= set(table["hypothesis"])
    assert not np.allclose(table["mean"].fillna(0), raw["mean"].fillna(0))
