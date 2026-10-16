"""Technical events as timestamped research records.

An event is detected at the close of its event date using only data known then (an RSI trough
at t-1 is confirmed, and therefore dated, at t). Each record stores the market state at that
moment and, separately, forward returns after fixed horizons. Forward returns are outcomes:
they are NaN when the horizon extends beyond the available data (right edge / freeze date)
and must never be used as features.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from bist_harness.data.market import adjusted_ohlc
from bist_harness.indicators.registry import calculate_indicators

HORIZONS = (1, 3, 5, 10)
RSI_LOW, RSI_HIGH = 35.0, 65.0
RSI_EXTREMA_ORDER = 3

STATE_COLUMNS = [
    "close", "rsi", "rsi_state", "st_state", "kama_state", "kama_slope_atr", "cloud_position",
    "volume_regime", "vol_regime", "bb_pct_b", "atr_pct", "dist_bb_mid",
]


def _new(flag: pd.Series) -> pd.Series:
    """True on the first bar of a run of True values."""
    flag = flag.fillna(False).astype(bool)
    return flag & ~flag.shift(1, fill_value=False)


def rsi_state(rsi: pd.Series) -> pd.Series:
    return pd.Series(np.where(rsi <= RSI_LOW, "local_low",
                              np.where(rsi >= RSI_HIGH, "local_high", "neutral")),
                     index=rsi.index, dtype=object).where(rsi.notna())


def rsi_extrema(rsi: pd.Series, order: int = RSI_EXTREMA_ORDER) -> pd.DataFrame:
    """RSI local trough/peak at bar t-1, confirmed (and dated) at bar t.

    Trough: rsi[t-1] is the minimum of rsi[t-1-order .. t] and <= RSI_LOW.
    """
    prev = rsi.shift(1)
    window_min = rsi.rolling(order + 2, min_periods=order + 2).min()
    window_max = rsi.rolling(order + 2, min_periods=order + 2).max()
    trough = (prev == window_min) & (prev <= RSI_LOW) & (rsi > prev)
    peak = (prev == window_max) & (prev >= RSI_HIGH) & (rsi < prev)
    return pd.DataFrame({"rsi_local_trough": trough, "rsi_local_peak": peak,
                         "rsi_extreme_value": prev.where(trough | peak)})


def forward_returns(close: pd.Series, horizons=HORIZONS) -> pd.DataFrame:
    """close[t+h]/close[t]-1; NaN where t+h is beyond the data (right-edge truncation)."""
    return pd.DataFrame({f"fwd_ret_{h}d": close.shift(-h) / close - 1 for h in horizons})


def bollinger_event_flags(px: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    low, high, close = px["low"], px["high"], px["close"]
    prev_close, prev_mid = close.shift(1), ind["bb_mid"].shift(1)
    lower_touch = _new(low <= ind["bb_lower"])
    upper_touch = _new(high >= ind["bb_upper"])
    mid_from_above = (prev_close > prev_mid) & (low <= ind["bb_mid"])
    mid_from_below = (prev_close < prev_mid) & (high >= ind["bb_mid"])
    return pd.DataFrame({
        "bb_lower_touch": lower_touch,
        "bb_upper_touch": upper_touch,
        "bb_middle_test_from_above": mid_from_above.fillna(False),
        "bb_middle_test_from_below": mid_from_below.fillna(False),
    })


EVENT_DIRECTION = {
    "bb_lower_touch": "bullish",
    "bb_upper_touch": "bearish",
    "bb_middle_test_from_above": "bullish",  # continuation of the uptrend if support holds
    "bb_middle_test_from_below": "bearish",  # continuation of the downtrend if resistance holds
    "rsi_local_trough": "bullish",
    "rsi_local_peak": "bearish",
}

FamilyDetector = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]
FAMILIES: dict[str, FamilyDetector] = {
    "bollinger": bollinger_event_flags,
    "rsi": lambda px, ind: rsi_extrema(ind["rsi"])[["rsi_local_trough", "rsi_local_peak"]],
}


def detect_reversal_events(
    df: pd.DataFrame,
    ticker: str,
    indicators: pd.DataFrame | None = None,
    families: tuple[str, ...] | None = None,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """All events of the selected families with market state and forward returns."""
    px = adjusted_ohlc(df) if "adj_close" in df else df
    ind = indicators if indicators is not None else calculate_indicators(df, include_sr=False)
    state = ind.copy()
    state["rsi_state"] = rsi_state(ind["rsi"])
    fwd = forward_returns(px["close"], horizons)
    flags = pd.concat([FAMILIES[f](px, ind) for f in (families or tuple(FAMILIES))], axis=1)
    bar = pd.Series(np.arange(len(px)), index=px.index)
    records = []
    for event_type in flags.columns:
        hit = flags.index[flags[event_type].fillna(False).astype(bool)]
        if len(hit) == 0:
            continue
        rec = state.loc[hit, [c for c in STATE_COLUMNS if c in state]].copy()
        rec = rec.join(fwd.loc[hit])
        rec["event_type"] = event_type
        rec["direction"] = EVENT_DIRECTION.get(event_type, "neutral")
        rec["bar"] = bar.loc[hit].values
        records.append(rec)
    if not records:
        return pd.DataFrame(columns=["ticker", "date", "event_type", "direction", "bar"])
    events = pd.concat(records).rename_axis("date").reset_index()
    events.insert(0, "ticker", ticker)
    for h in horizons:
        sign = np.where(events["direction"] == "bearish", -1.0, 1.0)
        ret = events[f"fwd_ret_{h}d"]
        events[f"success_{h}d"] = (ret * sign > 0).where(ret.notna())
    return events.sort_values(["date", "event_type"]).reset_index(drop=True)


def non_overlapping(events: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Keep an event only if `horizon` sessions passed since the last kept event of the same
    ticker and type, so forward windows of kept events do not overlap."""
    kept = []
    for _, grp in events.sort_values("bar").groupby(["ticker", "event_type"], sort=False):
        last = -np.inf
        for idx, b in zip(grp.index, grp["bar"], strict=True):
            if b - last >= horizon:
                kept.append(idx)
                last = b
    out = events.loc[sorted(kept)]
    out.attrs["raw_count"] = len(events)
    out.attrs["kept_count"] = len(out)
    return out


def drop_incomplete(events: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Remove events whose forward window is not fully observed; record how many."""
    col = f"fwd_ret_{horizon}d"
    out = events[events[col].notna()]
    out.attrs["right_edge_dropped"] = int(events[col].isna().sum())
    return out
