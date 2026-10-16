import numpy as np
import pandas as pd
import pytest
import ta
from conftest import assert_truncation_invariant

from bist_harness.indicators.core import atr
from bist_harness.indicators.ichimoku import calculate_ichimoku_state, ichimoku
from bist_harness.indicators.supertrend import calculate_supertrend_state, supertrend
from bist_harness.indicators.trend import calculate_kama_state, kama


def test_kama_matches_ta_after_seed(ohlcv):
    ours = kama(ohlcv["close"])
    ref = ta.momentum.KAMAIndicator(ohlcv["close"]).kama()
    np.testing.assert_allclose(ours.iloc[9:], ref.iloc[9:], atol=1e-9)
    assert ours.iloc[:9].isna().all()


def test_kama_constant_series_is_constant():
    s = pd.Series(np.full(50, 7.0))
    assert np.allclose(kama(s).dropna(), 7.0)


def test_kama_state_labels_and_crosses():
    close = pd.Series(np.r_[np.full(30, 100.0), np.linspace(100, 130, 30)])
    k = kama(close)
    a = pd.Series(1.0, index=close.index)
    st = calculate_kama_state(close, k, a)
    assert st["kama_state"].iloc[25] == "flattening"
    assert st["kama_state"].iloc[-1] == "rising"
    assert st["kama_distance"].iloc[-1] > 0
    dip = close.copy()
    dip.iloc[40] = 80
    st2 = calculate_kama_state(dip, kama(dip), a)
    assert st2["kama_cross_down"].iloc[40]
    assert st2["kama_cross_up"].iloc[41]


def test_supertrend_flips_on_trend_reversal():
    up = np.linspace(100, 150, 60)
    down = np.linspace(150, 90, 60)
    close = pd.Series(np.r_[up, down])
    st = supertrend(close + 1, close - 1, close)
    assert st["st_direction"].iloc[55] == 1
    assert st["st_direction"].iloc[-1] == -1
    flips = st["st_flip"][st["st_flip"] != 0]
    assert len(flips) == 1 and flips.iloc[0] == -1
    assert flips.index[0] > 60
    # bullish line sits below price, bearish line above
    assert (st["st_line"].iloc[20:55] < close.iloc[20:55]).all()
    assert (st["st_line"].iloc[-10:] > close.iloc[-10:]).all()


def test_supertrend_state(ohlcv):
    st = supertrend(ohlcv["high"], ohlcv["low"], ohlcv["close"])
    state = calculate_supertrend_state(st, ohlcv["close"])
    valid = state.dropna()
    assert set(valid["st_state"]) <= {"bullish", "bearish"}
    after_flip = valid[valid["st_flip"] != 0]
    assert (after_flip["st_bars_in_state"] == 1).all()


def test_ichimoku_spans_match_ta_with_displacement(ohlcv):
    ours = ichimoku(ohlcv["high"], ohlcv["low"])
    ref = ta.trend.IchimokuIndicator(ohlcv["high"], ohlcv["low"], visual=False)
    np.testing.assert_allclose(ours["tenkan"].dropna(), ref.ichimoku_conversion_line().dropna())
    np.testing.assert_allclose(ours["kijun"].dropna(), ref.ichimoku_base_line().dropna())
    expected_a = ref.ichimoku_a().shift(26)
    pd.testing.assert_series_equal(ours["senkou_a"], expected_a, check_names=False)
    assert "chikou" not in ours.columns


def test_ichimoku_state_positions():
    close = pd.Series(np.r_[np.full(80, 100.0), np.full(10, 120.0)])
    ich = ichimoku(close + 1, close - 1)
    st = calculate_ichimoku_state(ich, close)
    assert st["cloud_position"].iloc[-1] == "above"
    assert st["cloud_distance"].iloc[-1] > 0
    low_close = close.copy()
    low_close.iloc[-1] = 80
    st2 = calculate_ichimoku_state(ichimoku(low_close + 1, low_close - 1), low_close)
    assert st2["cloud_position"].iloc[-1] == "below"


@pytest.mark.parametrize(
    "func",
    [
        lambda d: kama(d["close"]),
        lambda d: calculate_kama_state(d["close"], kama(d["close"]),
                                       atr(d["high"], d["low"], d["close"])),
        lambda d: supertrend(d["high"], d["low"], d["close"]),
        lambda d: calculate_supertrend_state(supertrend(d["high"], d["low"], d["close"]),
                                             d["close"]),
        lambda d: ichimoku(d["high"], d["low"]),
        lambda d: calculate_ichimoku_state(ichimoku(d["high"], d["low"]), d["close"]),
    ],
    ids=["kama", "kama_state", "supertrend", "st_state", "ichimoku", "ichimoku_state"],
)
def test_truncation_invariance(func, ohlcv):
    assert_truncation_invariant(func, ohlcv)
