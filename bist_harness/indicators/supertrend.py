"""Supertrend (ATR bands with trailing logic) and its state."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_harness.indicators.core import atr


def supertrend(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 10, multiplier: float = 3.0
) -> pd.DataFrame:
    """Return supertrend line, direction (+1 bullish / -1 bearish) and flips."""
    atr_line = atr(high, low, close, window).to_numpy()
    hl2 = ((high + low) / 2).to_numpy()
    c = close.to_numpy(dtype=float)
    n = len(c)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    line = np.full(n, np.nan)
    start = window - 1
    for i in range(start, n):
        basic_up = hl2[i] + multiplier * atr_line[i]
        basic_lo = hl2[i] - multiplier * atr_line[i]
        if i == start:
            upper[i], lower[i], direction[i] = basic_up, basic_lo, 1.0
        else:
            upper[i] = basic_up if (basic_up < upper[i - 1] or c[i - 1] > upper[i - 1]) \
                else upper[i - 1]
            lower[i] = basic_lo if (basic_lo > lower[i - 1] or c[i - 1] < lower[i - 1]) \
                else lower[i - 1]
            if direction[i - 1] > 0 and c[i] < lower[i]:
                direction[i] = -1.0
            elif direction[i - 1] < 0 and c[i] > upper[i]:
                direction[i] = 1.0
            else:
                direction[i] = direction[i - 1]
        line[i] = lower[i] if direction[i] > 0 else upper[i]
    dir_s = pd.Series(direction, index=close.index)
    flip = dir_s.diff().fillna(0).div(2)
    return pd.DataFrame(
        {
            "st_line": line,
            "st_upper": upper,
            "st_lower": lower,
            "st_direction": dir_s,
            "st_flip": flip,  # +1 bullish flip, -1 bearish flip
        },
        index=close.index,
    )


def calculate_supertrend_state(st: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    state = st["st_direction"].map({1.0: "bullish", -1.0: "bearish"})
    run = st["st_direction"].groupby((st["st_direction"] != st["st_direction"].shift()).cumsum())
    return pd.DataFrame(
        {
            "st_state": state,
            "st_bars_in_state": run.cumcount() + 1,
            "st_flip": st["st_flip"],
            "st_distance": close / st["st_line"] - 1,
        }
    ).where(st["st_direction"].notna())
