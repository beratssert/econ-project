"""Ichimoku Cloud without look-ahead.

Senkou spans are displaced forward: the cloud at t is built from data up to t - displacement,
so it is known at t. The Chikou span (close shifted 26 bars back) is only meaningful in hindsight
and is deliberately not produced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _midpoint(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    return (high.rolling(window, min_periods=window).max()
            + low.rolling(window, min_periods=window).min()) / 2


def ichimoku(
    high: pd.Series,
    low: pd.Series,
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
    displacement: int = 26,
) -> pd.DataFrame:
    tenkan_line = _midpoint(high, low, tenkan)
    kijun_line = _midpoint(high, low, kijun)
    span_a_raw = (tenkan_line + kijun_line) / 2
    span_b_raw = _midpoint(high, low, senkou_b)
    span_a = span_a_raw.shift(displacement)
    span_b = span_b_raw.shift(displacement)
    return pd.DataFrame(
        {
            "tenkan": tenkan_line,
            "kijun": kijun_line,
            "senkou_a": span_a,
            "senkou_b": span_b,
            "cloud_top": np.fmax(span_a, span_b).where(span_a.notna() & span_b.notna()),
            "cloud_bottom": np.fmin(span_a, span_b).where(span_a.notna() & span_b.notna()),
        }
    )


def calculate_ichimoku_state(ich: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    top, bottom = ich["cloud_top"], ich["cloud_bottom"]
    position = pd.Series(
        np.where(close > top, "above", np.where(close < bottom, "below", "inside")),
        index=close.index, dtype=object,
    ).where(top.notna())
    tk = pd.Series(
        np.where(ich["tenkan"] > ich["kijun"], "bullish",
                 np.where(ich["tenkan"] < ich["kijun"], "bearish", "neutral")),
        index=close.index, dtype=object,
    ).where(ich["tenkan"].notna() & ich["kijun"].notna())
    color = pd.Series(np.where(ich["senkou_a"] >= ich["senkou_b"], "green", "red"),
                      index=close.index, dtype=object).where(top.notna())
    return pd.DataFrame(
        {
            "cloud_position": position,
            "tk_relation": tk,
            "cloud_color": color,
            "cloud_distance": np.where(close > top, close / top - 1,
                                       np.where(close < bottom, close / bottom - 1, 0.0)),
            "cloud_thickness": (top - bottom) / close,
        },
        index=close.index,
    ).where(top.notna())
