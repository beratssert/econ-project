"""Feature engineering: returns, volatility, volume, sector-relative and calendar features.

All features at date t use information available at the close of t. Forward returns are
outcomes, not features, and live in the event layer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_harness.universe import TIER_INDEX, TIER_NONE, PeerGroup

RETURN_WINDOWS = (1, 5, 10, 20, 60)
LAG_WINDOWS = (5, 10, 20, 60)


def price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return, volatility and volume features from a (cleaned) OHLCV frame."""
    close = df["adj_close"] if "adj_close" in df else df["close"]
    out = pd.DataFrame(index=df.index)
    for w in RETURN_WINDOWS:
        out[f"ret_{w}d"] = close / close.shift(w) - 1
    log_ret = np.log(close / close.shift(1))
    out["log_ret_1d"] = log_ret
    out["vol_20d_ann"] = log_ret.rolling(20, min_periods=20).std() * np.sqrt(252)
    out["vol_60d_ann"] = log_ret.rolling(60, min_periods=60).std() * np.sqrt(252)
    vol = df["volume"]
    out["volume_z_20d"] = (vol - vol.rolling(20, min_periods=20).mean()) / vol.rolling(
        20, min_periods=20
    ).std()
    out["turnover_try"] = df["close"] * vol
    out["ret_sign"] = np.sign(out["ret_1d"])
    out["down_streak"] = _streak(out["ret_1d"] < 0)
    out["up_streak"] = _streak(out["ret_1d"] > 0)
    sigma = out["ret_1d"].rolling(60, min_periods=60).std().shift(1)
    out["ret_1d_z"] = out["ret_1d"] / sigma
    return out


def _streak(flag: pd.Series) -> pd.Series:
    groups = (~flag).cumsum()
    return flag.astype(int).groupby(groups).cumsum()


def returns_panel(closes: dict[str, pd.Series], window: int) -> pd.DataFrame:
    """Dates x tickers matrix of `window`-day returns (union of dates, no forward fill)."""
    panel = pd.DataFrame(closes).sort_index()
    return panel / panel.shift(window) - 1


def sector_relative_features(
    closes: dict[str, pd.Series],
    peer_groups: dict[str, PeerGroup],
    benchmark: pd.Series | None = None,
    index_closes: dict[str, pd.Series] | None = None,
    windows: tuple[int, ...] = LAG_WINDOWS,
) -> pd.DataFrame:
    """Long frame (date, ticker) with peer-median returns and leave-one-out lag scores.

    lag_score_w = ret_w(stock) - median(ret_w(peers)); peers never include the stock itself
    except in the sector-index tier, which is flagged via `includes_self`.
    """
    index_closes = index_closes or {}
    frames = []
    for w in windows:
        panel = returns_panel(closes, w)
        bench = (benchmark / benchmark.shift(w) - 1) if benchmark is not None else None
        for ticker, group in peer_groups.items():
            if ticker not in panel:
                continue
            own = panel[ticker]
            if group.tier == TIER_INDEX and group.benchmark_index in index_closes:
                idx = index_closes[group.benchmark_index]
                peer_med = (idx / idx.shift(w) - 1).reindex(panel.index)
                n_peers = pd.Series(np.nan, index=panel.index)
                rank = pd.Series(np.nan, index=panel.index)
            elif group.tier == TIER_NONE or not group.peers:
                peer_med = pd.Series(np.nan, index=panel.index)
                n_peers = pd.Series(0.0, index=panel.index)
                rank = pd.Series(np.nan, index=panel.index)
            else:
                peers = panel[[p for p in group.peers if p in panel]]
                peer_med = peers.median(axis=1, skipna=True)
                n_peers = peers.notna().sum(axis=1).astype(float)
                rank = peers.lt(own, axis=0).sum(axis=1) / n_peers.replace(0, np.nan)
            frame = pd.DataFrame({
                "date": panel.index,
                "ticker": ticker,
                "window": w,
                "ret": own.values,
                "peer_median_ret": peer_med.values,
                "lag_score": (own - peer_med).values,
                "peer_rank_pct": rank.values,
                "n_peers": n_peers.values,
                "peer_tier": group.tier,
                "includes_self": group.includes_self,
                "rel_benchmark": (own - bench.reindex(panel.index)).values
                if bench is not None else np.nan,
            })
            frames.append(frame)
    long = pd.concat(frames, ignore_index=True)
    return long.dropna(subset=["ret"]).reset_index(drop=True)


def wide_sector_features(long: pd.DataFrame) -> pd.DataFrame:
    """Pivot long sector features to (date, ticker) rows with `<col>_<w>d` columns."""
    cols = ["ret", "peer_median_ret", "lag_score", "peer_rank_pct", "rel_benchmark"]
    wide = long.pivot_table(index=["date", "ticker"], columns="window", values=cols)
    wide.columns = [f"{c}_{w}d" for c, w in wide.columns]
    meta = long.groupby(["date", "ticker"])[["peer_tier", "includes_self"]].first()
    return wide.join(meta).reset_index()


def rolling_event_count(flags: pd.Series, window: int = 250) -> pd.Series:
    """How many events occurred in the trailing window, excluding today."""
    return flags.astype(float).shift(1).rolling(window, min_periods=1).sum()


def attach_calendar(features: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    cols = ["weekday", "weekday_num", "week_id", "is_half_day", "is_short_week",
            "post_holiday", "sequence_break"]
    return features.join(calendar[cols], how="left")


def macro_feature_panel(observations: dict[str, pd.DataFrame],
                        sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily as-of macro values (value known at each session close)."""
    left = pd.DataFrame({"date": pd.DatetimeIndex(sessions)}).sort_values("date")
    out = left.set_index("date")
    for name, frame in observations.items():
        right = frame.sort_values("available_from")[["available_from", "value", "obs_date"]]
        merged = pd.merge_asof(left, right, left_on="date", right_on="available_from",
                               direction="backward").set_index("date")
        out[name] = merged["value"]
        out[f"{name}_obs_date"] = merged["obs_date"]
    return out
