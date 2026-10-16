"""Support / resistance zones from confirmed pivots.

A pivot high at bar i (high[i] is the max of high[i-k .. i+k]) can only be known after bar i+k
closes, so every pivot carries a `confirmed_at` date and an analysis at t only uses pivots
confirmed by t. Pivots are clustered into zones with an ATR-based tolerance; zone strength
combines touch count, recency and volume.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_harness.indicators.core import atr


def find_pivots(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Pivot highs/lows with the date at which they become known (i + k)."""
    high, low = df["high"].to_numpy(), df["low"].to_numpy()
    vol = df["volume"].to_numpy()
    rows = []
    for i in range(k, len(df) - k):
        win_h = high[i - k : i + k + 1]
        win_l = low[i - k : i + k + 1]
        if high[i] == win_h.max() and (win_h == high[i]).sum() == 1:
            rows.append((df.index[i], df.index[i + k], high[i], "high", vol[i]))
        if low[i] == win_l.min() and (win_l == low[i]).sum() == 1:
            rows.append((df.index[i], df.index[i + k], low[i], "low", vol[i]))
    return pd.DataFrame(rows, columns=["date", "confirmed_at", "price", "kind", "volume"])


def _cluster(prices: np.ndarray, tolerance: float) -> list[np.ndarray]:
    order = np.argsort(prices)
    groups, current = [], [order[0]]
    for a, b in zip(order[:-1], order[1:], strict=True):
        if prices[b] - prices[a] <= tolerance:
            current.append(b)
        else:
            groups.append(np.array(current))
            current = [b]
    groups.append(np.array(current))
    return groups


def find_support_resistance(
    df: pd.DataFrame,
    as_of: pd.Timestamp | str | None = None,
    k: int = 5,
    tolerance_atr: float = 0.5,
    lookback: int = 250,
    min_touches: int = 1,
    pivots: pd.DataFrame | None = None,
    atr_line: pd.Series | None = None,
) -> pd.DataFrame:
    """Zones known at the close of `as_of` (default: last row)."""
    t = pd.Timestamp(as_of) if as_of is not None else df.index[-1]
    hist = df.loc[:t]
    pv = pivots if pivots is not None else find_pivots(hist, k)
    pos = len(hist) - 1
    start = hist.index[max(0, pos - lookback + 1)]
    pv = pv[(pv["confirmed_at"] <= t) & (pv["date"] >= start)]
    columns = ["level", "zone_low", "zone_high", "touches", "last_touch", "sessions_since",
               "volume_ratio", "strength", "type", "distance"]
    if pv.empty:
        return pd.DataFrame(columns=columns)
    a = atr_line if atr_line is not None else atr(hist["high"], hist["low"], hist["close"])
    tol = tolerance_atr * float(a.loc[t]) if pd.notna(a.loc[t]) else 0.01 * hist["close"].iloc[-1]
    close = float(hist["close"].iloc[-1])
    avg_vol = float(hist["volume"].iloc[-lookback:].mean())
    session_pos = {d: i for i, d in enumerate(hist.index)}
    zones = []
    prices = pv["price"].to_numpy()
    for grp in _cluster(prices, tol):
        members = pv.iloc[grp]
        if len(members) < min_touches:
            continue
        weights = members["volume"].to_numpy()
        level = float(np.average(members["price"], weights=weights if weights.sum() else None))
        last = members["date"].max()
        since = pos - session_pos[last]
        vol_ratio = float(members["volume"].mean() / avg_vol) if avg_vol else 1.0
        strength = len(members) * np.exp(-since / lookback) * np.sqrt(max(vol_ratio, 0.0))
        zones.append({
            "level": level,
            "zone_low": float(members["price"].min()),
            "zone_high": float(members["price"].max()),
            "touches": len(members),
            "last_touch": last,
            "sessions_since": since,
            "volume_ratio": vol_ratio,
            "strength": float(strength),
            "type": "support" if level < close else "resistance",
            "distance": level / close - 1,
        })
    return pd.DataFrame(zones, columns=columns).sort_values("level").reset_index(drop=True)


def support_resistance_series(
    df: pd.DataFrame, k: int = 5, tolerance_atr: float = 0.5, lookback: int = 250,
    min_touches: int = 2,
) -> pd.DataFrame:
    """Nearest support/resistance known at each close (causal), for features and events."""
    pivots = find_pivots(df, k)
    atr_line = atr(df["high"], df["low"], df["close"])
    rows = []
    for t in df.index:
        zones = find_support_resistance(df.loc[:t], t, k, tolerance_atr, lookback, min_touches,
                                        pivots=pivots[pivots["confirmed_at"] <= t],
                                        atr_line=atr_line)
        sup = zones[zones["type"] == "support"]
        res = zones[zones["type"] == "resistance"]
        s = sup.iloc[-1] if len(sup) else None
        r = res.iloc[0] if len(res) else None
        rows.append({
            "support": s["level"] if s is not None else np.nan,
            "support_strength": s["strength"] if s is not None else np.nan,
            "support_touches": s["touches"] if s is not None else np.nan,
            "resistance": r["level"] if r is not None else np.nan,
            "resistance_strength": r["strength"] if r is not None else np.nan,
            "resistance_touches": r["touches"] if r is not None else np.nan,
        })
    out = pd.DataFrame(rows, index=df.index)
    out["support_distance"] = df["close"] / out["support"] - 1
    out["resistance_distance"] = out["resistance"] / df["close"] - 1
    return out
