import numpy as np
import pandas as pd
from conftest import assert_truncation_invariant

from bist_harness.indicators.support_resistance import (
    find_pivots,
    find_support_resistance,
    support_resistance_series,
)


def range_bound(n=120):
    """Price oscillating between ~90 and ~110 so both levels are touched repeatedly."""
    t = np.arange(n)
    close = 100 + 10 * np.sin(2 * np.pi * t / 20)
    idx = pd.bdate_range("2024-01-02", periods=n)
    return pd.DataFrame({"open": close, "high": close + 0.5, "low": close - 0.5,
                         "close": close, "volume": 1000.0}, index=idx)


def test_pivots_are_confirmed_k_bars_later():
    df = range_bound()
    pv = find_pivots(df, k=5)
    assert not pv.empty
    pairs = zip(pv.date, pv.confirmed_at, strict=True)
    lags = [df.index.get_loc(c) - df.index.get_loc(d) for d, c in pairs]
    assert set(lags) == {5}
    highs = pv[pv.kind == "high"]["price"]
    assert np.allclose(highs, 110.5, atol=0.2)


def test_zones_cluster_repeated_touches():
    df = range_bound()
    zones = find_support_resistance(df, k=5, min_touches=2)
    assert {"support", "resistance"} <= set(zones["type"])
    res = zones[zones["type"] == "resistance"].iloc[0]
    sup = zones[zones["type"] == "support"].iloc[-1]
    assert abs(res["level"] - 110.5) < 0.5 and res["touches"] >= 4
    assert abs(sup["level"] - 89.5) < 0.5
    assert res["strength"] > 0


def test_unconfirmed_pivot_is_invisible():
    df = range_bound()
    pv = find_pivots(df, k=5)
    last_pivot = pv.iloc[-1]
    before = df.index[df.index.get_loc(last_pivot.confirmed_at) - 1]
    zones_before = find_support_resistance(df, as_of=before, k=5)
    zones_at = find_support_resistance(df, as_of=last_pivot.confirmed_at, k=5)
    assert zones_before["touches"].sum() + 1 == zones_at["touches"].sum()


def test_empty_when_no_pivots():
    df = range_bound(8)
    assert find_support_resistance(df, k=5).empty


def test_series_nearest_levels(ohlcv):
    sr = support_resistance_series(ohlcv.iloc[:200])
    valid = sr.dropna(subset=["support"])
    assert (valid["support"] < ohlcv["close"].loc[valid.index]).all()
    valid_r = sr.dropna(subset=["resistance"])
    assert (valid_r["resistance"] > ohlcv["close"].loc[valid_r.index]).all()


def test_series_truncation_invariance(ohlcv):
    df = ohlcv.iloc[:220]
    assert_truncation_invariant(lambda d: support_resistance_series(d), df,
                                points=[100, 160, 218])
