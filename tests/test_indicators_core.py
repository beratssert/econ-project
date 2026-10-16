import numpy as np
import pandas as pd
import pytest
import ta
from conftest import assert_truncation_invariant

from bist_harness.indicators.core import (
    atr,
    bollinger,
    ema,
    macd,
    rsi,
    sma,
    true_range,
    volatility_regime,
)


def test_sma_ema_known_values():
    s = pd.Series([1.0, 2, 3, 4, 5])
    assert sma(s, 3).tolist()[2:] == [2.0, 3.0, 4.0]
    assert np.isnan(sma(s, 3).iloc[1])
    e = ema(s, 3)  # alpha = 0.5, seeded with first value
    assert e.iloc[2] == pytest.approx(2.25)
    assert e.iloc[3] == pytest.approx(3.125)


def test_rsi_matches_ta(ohlcv):
    ours = rsi(ohlcv["close"], 14)
    ref = ta.momentum.RSIIndicator(ohlcv["close"], 14).rsi()
    pd.testing.assert_series_equal(ours, ref, check_names=False, atol=1e-9)


def test_rsi_extremes():
    up = pd.Series(np.arange(1, 40, dtype=float))
    assert rsi(up).iloc[-1] == 100.0
    down = pd.Series(np.arange(40, 1, -1, dtype=float))
    assert rsi(down).iloc[-1] == pytest.approx(0.0)


def test_macd_matches_ta(ohlcv):
    ours = macd(ohlcv["close"])
    ref = ta.trend.MACD(ohlcv["close"])
    valid = ours["macd_signal"].notna()
    np.testing.assert_allclose(ours["macd"][valid], ref.macd()[valid], atol=1e-9)
    np.testing.assert_allclose(ours["macd_signal"][valid].iloc[30:],
                               ref.macd_signal()[valid].iloc[30:], atol=1e-6)


def test_bollinger_matches_ta(ohlcv):
    ours = bollinger(ohlcv["close"])
    ref = ta.volatility.BollingerBands(ohlcv["close"], 20, 2)
    np.testing.assert_allclose(ours["bb_upper"].dropna(), ref.bollinger_hband().dropna(),
                               atol=1e-9)
    np.testing.assert_allclose(ours["bb_lower"].dropna(), ref.bollinger_lband().dropna(),
                               atol=1e-9)
    row = ours.dropna().iloc[-1]
    assert row["bb_pct_b"] == pytest.approx(
        (ohlcv["close"].iloc[-1] - row["bb_lower"]) / (row["bb_upper"] - row["bb_lower"])
    )


def test_atr_matches_ta(ohlcv):
    ours = atr(ohlcv["high"], ohlcv["low"], ohlcv["close"], 14)
    ref = ta.volatility.AverageTrueRange(ohlcv["high"], ohlcv["low"], ohlcv["close"], 14)
    np.testing.assert_allclose(ours.iloc[13:], ref.average_true_range().iloc[13:], atol=1e-9)
    assert ours.iloc[:13].isna().all()


def test_true_range_uses_previous_close():
    h, lo, c = pd.Series([10.0, 12]), pd.Series([9.0, 11]), pd.Series([9.5, 11.5])
    assert true_range(h, lo, c).tolist() == [1.0, 2.5]


def test_volatility_regime_labels():
    calm = pd.Series(np.r_[np.full(300, 0.01), [0.05]])
    reg = volatility_regime(calm)
    assert reg.iloc[-1] == "high"
    assert reg.iloc[:59].isna().all()


@pytest.mark.parametrize(
    "func",
    [
        lambda d: sma(d["close"], 20),
        lambda d: ema(d["close"], 20),
        lambda d: rsi(d["close"]),
        lambda d: macd(d["close"]),
        lambda d: bollinger(d["close"]),
        lambda d: atr(d["high"], d["low"], d["close"]),
        lambda d: volatility_regime(atr(d["high"], d["low"], d["close"]) / d["close"]),
    ],
    ids=["sma", "ema", "rsi", "macd", "bollinger", "atr", "vol_regime"],
)
def test_truncation_invariance(func, ohlcv):
    assert_truncation_invariant(func, ohlcv)
