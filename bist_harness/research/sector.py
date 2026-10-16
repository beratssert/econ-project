"""Scenario 1: sector laggards and catch-up.

A laggard is a stock in the bottom quantile of its leave-one-out peer group over a lookback
window while its peers are strong (positive peer-median return). The outcome is the forward
return of the stock minus the forward return of the same peers ('relative forward return').
Signals are thinned to non-overlapping events per ticker before inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_harness.research.stats import bh_fdr, random_baseline_pvalue, summarize_outcomes
from bist_harness.universe import TIER_NONE, PeerGroup

LAGGARD_Q = 0.2
LEADER_Q = 0.8


def rank_sector_laggards(sector_long: pd.DataFrame, as_of, window: int = 20) -> pd.DataFrame:
    """Snapshot ranking at `as_of`: lag score, peer rank and leader/laggard label."""
    snap = sector_long[(sector_long["date"] == pd.Timestamp(as_of))
                       & (sector_long["window"] == window)].copy()
    snap["label"] = np.where(snap["peer_rank_pct"] <= LAGGARD_Q, "laggard",
                             np.where(snap["peer_rank_pct"] >= LEADER_Q, "leader", "middle"))
    snap.loc[snap["peer_rank_pct"].isna(), "label"] = "unranked"
    snap["sector_strong"] = snap["peer_median_ret"] > 0
    return snap.sort_values("lag_score").reset_index(drop=True)


def forward_relative_returns(
    closes: dict[str, pd.Series],
    peer_groups: dict[str, PeerGroup],
    horizons: tuple[int, ...] = (5, 10, 20),
) -> pd.DataFrame:
    """Outcome table: fwd return of stock minus median fwd return of its peers (NaN at edge)."""
    panel = pd.DataFrame(closes).sort_index()
    frames = []
    for h in horizons:
        fwd = panel.shift(-h) / panel - 1
        for ticker, group in peer_groups.items():
            if ticker not in fwd or group.tier == TIER_NONE or not group.peers:
                continue
            peers = [p for p in group.peers if p in fwd]
            peer_fwd = fwd[peers].median(axis=1)
            frames.append(pd.DataFrame({
                "date": fwd.index, "ticker": ticker, "horizon": h,
                "fwd_ret": fwd[ticker].values, "fwd_peer_median": peer_fwd.values,
                "fwd_rel": (fwd[ticker] - peer_fwd).values,
            }))
    return pd.concat(frames, ignore_index=True)


def catchup_signals(
    sector_long: pd.DataFrame,
    window: int,
    laggard_q: float = LAGGARD_Q,
    require_sector_strong: bool = True,
) -> pd.DataFrame:
    """All (date, ticker) where the stock is a laggard of a strong peer group."""
    s = sector_long[(sector_long["window"] == window) & sector_long["peer_rank_pct"].notna()]
    cond = s["peer_rank_pct"] <= laggard_q
    if require_sector_strong:
        cond &= s["peer_median_ret"] > 0
    return s[cond & ~s["includes_self"]].copy()


def thin_signals(signals: pd.DataFrame, sessions: pd.DatetimeIndex, cooldown: int) -> pd.DataFrame:
    """Keep the first signal per ticker, then the next one at least `cooldown` sessions later."""
    pos = pd.Series(np.arange(len(sessions)), index=sessions)
    sig = signals.assign(bar=signals["date"].map(pos)).dropna(subset=["bar"])
    kept = []
    for _, grp in sig.sort_values("bar").groupby("ticker"):
        last = -np.inf
        for idx, b in zip(grp.index, grp["bar"], strict=True):
            if b - last >= cooldown:
                kept.append(idx)
                last = b
    out = sig.loc[kept].sort_values(["date", "ticker"])
    out.attrs["raw_signals"] = len(signals)
    return out


def attach_outcomes(signals: pd.DataFrame, outcomes: pd.DataFrame, horizon: int) -> pd.DataFrame:
    o = outcomes[outcomes["horizon"] == horizon][["date", "ticker", "fwd_ret", "fwd_rel"]]
    return signals.merge(o, on=["date", "ticker"], how="left")


def classify_laggard(fund_change: float | None, macro_hard_risk: bool | None) -> str:
    """'structural' if fundamentals deteriorate, 'temporary' if stable/improving, else 'unknown'.

    `fund_change` is a composite change score (e.g. YTD net-income growth or margin change)
    known at the signal date. Macro hard risk alone does not make a laggard structural but is
    reported alongside.
    """
    if fund_change is None or pd.isna(fund_change):
        return "unknown"
    return "structural" if fund_change < 0 else "temporary"


def evaluate_catchup(
    sector_long: pd.DataFrame,
    outcomes: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    windows: tuple[int, ...] = (5, 10, 20),
    horizons: tuple[int, ...] = (5, 10, 20),
    period: tuple | None = None,
    n_boot: int = 2000,
    hypothesis_id: str = "H1.1",
) -> pd.DataFrame:
    """H1.1 grid: lookback window x forward horizon, non-overlapping events, clustered stats."""
    rows = []
    lo, hi = (pd.Timestamp(period[0]), pd.Timestamp(period[1])) if period else (None, None)
    for w in windows:
        signals = catchup_signals(sector_long, w)
        if lo is not None:
            signals = signals[(signals["date"] >= lo) & (signals["date"] <= hi)]
        for h in horizons:
            events = attach_outcomes(thin_signals(signals, sessions, h), outcomes, h)
            events = events.dropna(subset=["fwd_rel"])
            pool = outcomes[(outcomes["horizon"] == h)]
            if lo is not None:
                pool = pool[(pool["date"] >= lo) & (pool["date"] <= hi)]
            s = summarize_outcomes(events["fwd_rel"], events["date"], "greater", n_boot=n_boot)
            rows.append({
                "hypothesis": hypothesis_id, "lookback": w, "horizon": h,
                **s.to_dict(),
                "false_positive_rate": 1 - s.hit_rate if s.n else np.nan,
                "median_catch_up": float(events.loc[events["fwd_rel"] > 0, "fwd_rel"].median())
                if s.n else np.nan,
                "p_random_baseline": random_baseline_pvalue(
                    s.mean, pool["fwd_rel"], s.n, seed=w * 100 + h) if s.n else np.nan,
                "raw_signals": len(signals),
            })
    table = pd.DataFrame(rows)
    return table


def apply_family_fdr(table: pd.DataFrame, p_col: str = "p_cluster_bootstrap",
                     alpha: float = 0.10) -> pd.DataFrame:
    fdr = bh_fdr(table[p_col].values, alpha)
    out = table.copy()
    out["q_value"] = fdr["q"].values
    out["fdr_reject"] = fdr["reject"].values
    return out


def compare_groups(events: pd.DataFrame, group_col: str, value_col: str = "fwd_rel",
                   n_boot: int = 1000) -> pd.DataFrame:
    """Per-group outcome summaries (e.g. confirmed vs unconfirmed, structural vs temporary)."""
    rows = []
    for name, grp in events.groupby(group_col):
        s = summarize_outcomes(grp[value_col], grp["date"], "greater", n_boot=n_boot)
        rows.append({group_col: name, **s.to_dict()})
    return pd.DataFrame(rows)


def false_positives(events: pd.DataFrame, value_col: str = "fwd_rel") -> pd.DataFrame:
    """Laggards that kept underperforming after the signal (for the report)."""
    return events[events[value_col] < 0].sort_values(value_col)
