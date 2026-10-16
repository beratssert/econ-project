"""Core technical indicators: SMA, EMA, RSI, MACD, Bollinger Bands, ATR.

All indicators are causal: the value at t uses only data up to and including t. This is
enforced by truncation-invariance tests (f(x[:t])[t] == f(x)[t]).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder RSI (exponential smoothing with alpha = 1/window)."""
    diff = close.diff()
    up = diff.where(diff > 0, 0.0)
    down = -diff.where(diff < 0, 0.0)
    avg_up = up.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_down = down.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_up / avg_down
    out = 100 - 100 / (1 + rs)
    out = out.where(avg_down != 0, 100.0)
    return out.where(avg_up.notna()).rename("rsi")


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig})


def bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands with population standard deviation (ddof=0)."""
    mid = sma(close, window)
    std = close.rolling(window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    return pd.DataFrame(
        {
            "bb_mid": mid,
            "bb_upper": upper,
            "bb_lower": lower,
            "bb_bandwidth": (upper - lower) / mid,
            "bb_pct_b": (close - lower) / (upper - lower),
        }
    )


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev = close.shift(1)
    return pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)


def wilder_smooth(values: pd.Series, window: int) -> pd.Series:
    """Wilder smoothing seeded with the simple mean of the first `window` values."""
    arr = values.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan)
    if len(arr) >= window:
        out[window - 1] = arr[:window].mean()
        for i in range(window, len(arr)):
            out[i] = (out[i - 1] * (window - 1) + arr[i]) / window
    return pd.Series(out, index=values.index)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    return wilder_smooth(true_range(high, low, close), window).rename("atr")


def rolling_percentile_rank(
    series: pd.Series, window: int = 252, min_periods: int = 60
) -> pd.Series:
    """Percentile of today's value within the trailing window (today included)."""
    return series.rolling(window, min_periods=min_periods).apply(
        lambda w: (w[:-1] < w[-1]).mean() if len(w) > 1 else np.nan, raw=True
    )


def volatility_regime(
    atr_pct: pd.Series, window: int = 252, low: float = 0.25, high: float = 0.75
) -> pd.Series:
    """'low' / 'normal' / 'high' from the trailing percentile rank of ATR% (causal)."""
    rank = rolling_percentile_rank(atr_pct, window)
    regime = pd.Series(np.where(rank >= high, "high", np.where(rank <= low, "low", "normal")),
                       index=atr_pct.index, dtype=object)
    return regime.where(rank.notna())
