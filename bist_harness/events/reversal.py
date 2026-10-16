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


def supertrend_event_flags(px: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "st_flip_bullish": ind["st_flip"] == 1,
        "st_flip_bearish": ind["st_flip"] == -1,
    })


def kama_event_flags(px: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    state, prev = ind["kama_state"], ind["kama_state"].shift(1)
    changed = ind["kama_state_change"].fillna(False).astype(bool)
    return pd.DataFrame({
        "kama_cross_up": ind["kama_cross_up"].fillna(False).astype(bool),
        "kama_cross_down": ind["kama_cross_down"].fillna(False).astype(bool),
        "kama_slope_to_rising": changed & (state == "rising"),
        "kama_slope_to_falling": changed & (state == "falling"),
        "kama_flattening_after_fall": changed & (state == "flattening") & (prev == "falling"),
    })


def ichimoku_event_flags(px: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    pos, prev = ind["cloud_position"], ind["cloud_position"].shift(1)
    known = pos.notna() & prev.notna()
    top, bottom = ind["cloud_top"], ind["cloud_bottom"]
    return pd.DataFrame({
        "ichimoku_breakout_up": known & (pos == "above") & (prev != "above"),
        "ichimoku_breakout_down": known & (pos == "below") & (prev != "below"),
        "ichimoku_rejection_from_below": known & (prev == "below") & (pos == "below")
        & (px["high"] >= bottom),
        "ichimoku_rejection_from_above": known & (prev == "above") & (pos == "above")
        & (px["low"] <= top),
        "ichimoku_reentry": known & (pos == "inside") & (prev != "inside"),
    })


def sr_event_flags(px: pd.DataFrame, ind: pd.DataFrame, tol_atr: float = 0.25) -> pd.DataFrame:
    if "support" not in ind or "resistance" not in ind:  # S/R not computed for this frame
        return pd.DataFrame({"support_touch": False, "resistance_touch": False}, index=ind.index)
    tol = tol_atr * ind["atr"]
    sup, res = ind["support"], ind["resistance"]
    support_touch = (px["low"] <= sup + tol) & (px["close"] >= sup - tol)
    resistance_touch = (px["high"] >= res - tol) & (px["close"] <= res + tol)
    return pd.DataFrame({
        "support_touch": _new(support_touch & sup.notna()),
        "resistance_touch": _new(resistance_touch & res.notna()),
    })


EVENT_DIRECTION = {
    "bb_lower_touch": "bullish",
    "bb_upper_touch": "bearish",
    "bb_middle_test_from_above": "bullish",  # continuation of the uptrend if support holds
    "bb_middle_test_from_below": "bearish",  # continuation of the downtrend if resistance holds
    "rsi_local_trough": "bullish",
    "rsi_local_peak": "bearish",
    "st_flip_bullish": "bullish",
    "st_flip_bearish": "bearish",
    "kama_cross_up": "bullish",
    "kama_cross_down": "bearish",
    "kama_slope_to_rising": "bullish",
    "kama_slope_to_falling": "bearish",
    "kama_flattening_after_fall": "bullish",
    "ichimoku_breakout_up": "bullish",
    "ichimoku_breakout_down": "bearish",
    "ichimoku_rejection_from_below": "bearish",
    "ichimoku_rejection_from_above": "bullish",
    "ichimoku_reentry": "neutral",
    "support_touch": "bullish",
    "resistance_touch": "bearish",
}

FamilyDetector = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]
FAMILIES: dict[str, FamilyDetector] = {
    "bollinger": bollinger_event_flags,
    "rsi": lambda px, ind: rsi_extrema(ind["rsi"])[["rsi_local_trough", "rsi_local_peak"]],
    "supertrend": supertrend_event_flags,
    "kama": kama_event_flags,
    "ichimoku": ichimoku_event_flags,
    "sr": sr_event_flags,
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
    families = families or tuple(FAMILIES)
    ind = indicators if indicators is not None else calculate_indicators(
        df, include_sr="sr" in families
    )
    state = ind.copy()
    state["rsi_state"] = rsi_state(ind["rsi"])
    fwd = forward_returns(px["close"], horizons)
    flags = pd.concat([FAMILIES[f](px, ind) for f in families], axis=1)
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


def calculate_reversal_strength(
    df: pd.DataFrame, events: pd.DataFrame, horizons: tuple[int, ...] = (1, 3, 5, 10)
) -> pd.DataFrame:
    """Direction-adjusted reversal strength plus max favourable/adverse excursion.

    For bar t and horizon h (bars t+1..t+h): mfe = max(high)/close_t - 1 and
    mae = min(low)/close_t - 1 for bullish events (mirrored for bearish ones);
    strength = forward return x direction sign. NaN if the window is incomplete.
    """
    px = adjusted_ohlc(df) if "adj_close" in df else df
    high, low, close = (px[c].to_numpy() for c in ("high", "low", "close"))
    n = len(close)
    out = events.copy()
    sign = np.where(out["direction"] == "bearish", -1.0, 1.0)
    for h in horizons:
        mfe, mae, strength = [], [], []
        for b, sg in zip(out["bar"].astype(int), sign, strict=True):
            if b + h >= n:
                mfe.append(np.nan)
                mae.append(np.nan)
                strength.append(np.nan)
                continue
            hi = high[b + 1 : b + h + 1].max() / close[b] - 1
            lo = low[b + 1 : b + h + 1].min() / close[b] - 1
            fav, adv = (hi, lo) if sg > 0 else (-lo, -hi)
            mfe.append(fav)
            mae.append(adv)
            strength.append((close[b + h] / close[b] - 1) * sg)
        out[f"mfe_{h}d"] = mfe
        out[f"mae_{h}d"] = mae
        out[f"strength_{h}d"] = strength
    return out
