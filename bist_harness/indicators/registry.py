"""calculate_indicators(): all technical indicators and states for one price history."""

from __future__ import annotations

import pandas as pd

from bist_harness.data.market import adjusted_ohlc
from bist_harness.indicators.core import atr, bollinger, ema, macd, rsi, sma, volatility_regime
from bist_harness.indicators.ichimoku import calculate_ichimoku_state, ichimoku
from bist_harness.indicators.supertrend import calculate_supertrend_state, supertrend
from bist_harness.indicators.support_resistance import support_resistance_series
from bist_harness.indicators.trend import calculate_kama_state, kama

DEFAULT_CONFIG = {
    "sma": [20, 50, 200],
    "ema": [12, 26, 50],
    "rsi": 14,
    "bollinger": {"window": 20, "num_std": 2.0},
    "atr": 14,
    "kama": {"window": 10, "fast": 2, "slow": 30},
    "supertrend": {"window": 10, "multiplier": 3.0},
    "ichimoku": {"tenkan": 9, "kijun": 26, "senkou_b": 52},
    "support_resistance": {"k": 5, "tolerance_atr": 0.5, "lookback": 250, "min_touches": 2},
    "volume_z": 20,
}


def calculate_indicators(
    df: pd.DataFrame, config: dict | None = None, include_sr: bool = True
) -> pd.DataFrame:
    """Compute indicators on adjusted OHLC (if `adj_close` present). Causal by construction."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    px = adjusted_ohlc(df) if "adj_close" in df else df
    h, lo, c, v = px["high"], px["low"], px["close"], px["volume"]
    out = pd.DataFrame(index=df.index)
    out["close"] = c
    for w in cfg["sma"]:
        out[f"sma_{w}"] = sma(c, w)
    for w in cfg["ema"]:
        out[f"ema_{w}"] = ema(c, w)
    out["rsi"] = rsi(c, cfg["rsi"])
    out = out.join(macd(c))
    out = out.join(bollinger(c, **cfg["bollinger"]))
    out["atr"] = atr(h, lo, c, cfg["atr"])
    out["atr_pct"] = out["atr"] / c
    out["vol_regime"] = volatility_regime(out["atr_pct"])
    k = kama(c, **cfg["kama"])
    out = out.join(calculate_kama_state(c, k, out["atr"]))
    st = supertrend(h, lo, c, **cfg["supertrend"])
    out["st_line"] = st["st_line"]
    out = out.join(calculate_supertrend_state(st, c))
    ich = ichimoku(h, lo, **cfg["ichimoku"])
    out = out.join(ich).join(calculate_ichimoku_state(ich, c))
    w = cfg["volume_z"]
    out["volume"] = v
    out["volume_z"] = (v - v.rolling(w, min_periods=w).mean()) / v.rolling(w, min_periods=w).std()
    out["volume_regime"] = pd.cut(out["volume_z"], [-float("inf"), -1, 1, float("inf")],
                                  labels=["low", "normal", "high"]).astype(object)
    out["dist_bb_mid"] = c / out["bb_mid"] - 1
    out["dist_bb_lower"] = c / out["bb_lower"] - 1
    out["dist_bb_upper"] = c / out["bb_upper"] - 1
    if include_sr:
        out = out.join(support_resistance_series(px, **cfg["support_resistance"]))
    return out
