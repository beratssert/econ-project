"""Adaptive trend: Kaufman Adaptive Moving Average (KAMA) and its state."""

from __future__ import annotations

import numpy as np
import pandas as pd


def kama(close: pd.Series, window: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    """KAMA seeded with the close at index window-1, then adaptive smoothing (causal)."""
    values = close.to_numpy(dtype=float)
    n = len(values)
    out = np.full(n, np.nan)
    if n < window:
        return pd.Series(out, index=close.index, name="kama")
    fast_sc, slow_sc = 2 / (fast + 1), 2 / (slow + 1)
    out[window - 1] = values[window - 1]
    abs_diff = np.abs(np.diff(values, prepend=np.nan))
    for i in range(window, n):
        change = abs(values[i] - values[i - window])
        volatility = abs_diff[i - window + 1 : i + 1].sum()
        er = change / volatility if volatility != 0 else 0.0
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        out[i] = out[i - 1] + sc * (values[i] - out[i - 1])
    return pd.Series(out, index=close.index, name="kama")


def calculate_kama_state(
    close: pd.Series,
    kama_line: pd.Series,
    atr_line: pd.Series,
    slope_lag: int = 5,
    flat_threshold: float = 0.5,
) -> pd.DataFrame:
    """KAMA slope state, price/KAMA crosses and distance.

    slope_atr = (KAMA_t - KAMA_{t-lag}) / ATR_t. |slope_atr| < flat_threshold is 'flattening'.
    """
    slope = (kama_line - kama_line.shift(slope_lag)) / atr_line
    state = pd.Series(
        np.where(slope > flat_threshold, "rising",
                 np.where(slope < -flat_threshold, "falling", "flattening")),
        index=close.index, dtype=object,
    ).where(slope.notna())
    above = close > kama_line
    prev_above = above.shift(1)
    valid = kama_line.notna() & kama_line.shift(1).notna()
    cross_up = valid & above & (prev_above == False)  # noqa: E712 - object dtype after shift
    cross_down = valid & ~above & (prev_above == True)  # noqa: E712
    prev_state = state.shift(1)
    return pd.DataFrame(
        {
            "kama": kama_line,
            "kama_slope_atr": slope,
            "kama_state": state,
            "kama_state_change": state.notna() & prev_state.notna() & (state != prev_state),
            "kama_cross_up": cross_up,
            "kama_cross_down": cross_down,
            "kama_distance": close / kama_line - 1,
        }
    )
