"""Scenario 4: quarterly fundamental changes and post-disclosure price reaction.

Day 0 is `available_from`, the first session whose close follows the KAP disclosure.
CAR[0,+h] is the return from the close of day -1 to the close of day +h minus the benchmark's
return over the same window (XU100 or the leave-one-out sector basket). With roughly seven
disclosure seasons the sample is shallow: results are descriptive, standard errors are clustered
by disclosure week, and there is no separate holdout period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_harness.research.stats import cluster_bootstrap
from bist_harness.universe import TIER_NONE, PeerGroup

HORIZONS = (1, 5, 20)


def _window_return(series: pd.Series, start_pos: int, end_pos: int) -> float:
    if start_pos < 0 or end_pos >= len(series):
        return np.nan
    return float(series.iloc[end_pos] / series.iloc[start_pos] - 1)


def disclosure_event_returns(
    events: pd.DataFrame,
    closes: dict[str, pd.Series],
    benchmark: pd.Series,
    peer_groups: dict[str, PeerGroup],
    horizons: tuple[int, ...] = HORIZONS,
    pre_window: int = 5,
) -> pd.DataFrame:
    """Raw, market-adjusted and sector-adjusted returns around each disclosure."""
    panel = pd.DataFrame(closes).sort_index()
    bench = benchmark.reindex(panel.index)
    rows = []
    for ev in events.itertuples():
        if ev.ticker not in panel or pd.isna(ev.available_from):
            continue
        idx = panel.index
        if ev.available_from not in idx:
            continue
        d0 = idx.get_loc(ev.available_from)
        stock = panel[ev.ticker]
        group = peer_groups.get(ev.ticker)
        peers = [p for p in (group.peers if group and group.tier != TIER_NONE else ())
                 if p in panel]
        rec = {"ticker": ev.ticker, "fiscal_period": ev.fiscal_period,
               "available_from": ev.available_from, "is_bank": ev.is_bank}
        for h in horizons:
            r = _window_return(stock, d0 - 1, d0 + h)
            m = _window_return(bench, d0 - 1, d0 + h)
            peer_vals = [v for p in peers
                         if not np.isnan(v := _window_return(panel[p], d0 - 1, d0 + h))]
            peer_r = float(np.median(peer_vals)) if peer_vals else np.nan
            rec[f"ret_{h}d"] = r
            rec[f"car_xu100_{h}d"] = r - m
            rec[f"car_sector_{h}d"] = r - peer_r
        rec["pre_drift_xu100"] = _window_return(stock, d0 - 1 - pre_window, d0 - 1) - \
            _window_return(bench, d0 - 1 - pre_window, d0 - 1)
        rows.append(rec)
    out = pd.DataFrame(rows)
    if not out.empty:
        iso = pd.DatetimeIndex(out["available_from"]).isocalendar()
        out["disclosure_week"] = (iso["year"].astype(str) + "-W"
                                  + iso["week"].astype(str).str.zfill(2)).values
    return out


def add_change_buckets(
    reactions: pd.DataFrame, changes: pd.DataFrame, metrics: tuple[str, ...]
) -> pd.DataFrame:
    """Merge fundamental change metrics and label terciles (computed within non-banks/banks)."""
    keep = ["ticker", "fiscal_period", *metrics]
    out = reactions.merge(changes[keep].drop_duplicates(["ticker", "fiscal_period"]),
                          on=["ticker", "fiscal_period"], how="left")
    for m in metrics:
        out[f"{m}_tercile"] = out.groupby("is_bank")[m].transform(
            lambda s: pd.qcut(s.rank(method="first"), 3, labels=["low", "mid", "high"])
            if s.notna().sum() >= 3 else pd.Series(np.nan, index=s.index)
        )
    return out


def composite_fundamental_score(df: pd.DataFrame, positive: tuple[str, ...],
                                negative: tuple[str, ...] = ()) -> pd.Series:
    """Mean of cross-sectional z-scores; `negative` metrics are sign-flipped (e.g. leverage)."""
    parts = []
    for col in positive:
        parts.append((df[col] - df[col].mean()) / df[col].std())
    for col in negative:
        parts.append(-(df[col] - df[col].mean()) / df[col].std())
    return pd.concat(parts, axis=1).mean(axis=1, skipna=True)


def clustered_ols(y, x, clusters) -> dict:
    """Univariate OLS y = a + b x with cluster-robust (CR0) standard errors."""
    df = pd.DataFrame({"y": y, "x": x, "c": clusters}).dropna()
    n = len(df)
    if n < 3 or df["c"].nunique() < 2:
        return {"n": n, "clusters": df["c"].nunique(), "beta": np.nan, "se": np.nan,
                "t": np.nan}
    X = np.column_stack([np.ones(n), df["x"].to_numpy()])
    yv = df["y"].to_numpy()
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ yv
    resid = yv - X @ beta
    meat = np.zeros((2, 2))
    for _, idx in df.groupby("c").indices.items():
        s = X[idx].T @ resid[idx]
        meat += np.outer(s, s)
    g = df["c"].nunique()
    adj = g / (g - 1) * (n - 1) / (n - 2)
    cov = adj * xtx_inv @ meat @ xtx_inv
    se = float(np.sqrt(cov[1, 1]))
    return {"n": n, "clusters": g, "beta": float(beta[1]), "se": se,
            "t": float(beta[1] / se) if se > 0 else np.nan}


def group_reaction_table(df: pd.DataFrame, group_col: str, value_cols: tuple[str, ...],
                         n_boot: int = 1000) -> pd.DataFrame:
    """Descriptive table: mean/median CAR per group with week-clustered bootstrap CIs."""
    rows = []
    for name, grp in df.groupby(group_col, observed=True):
        for col in value_cols:
            vals = grp[[col, "disclosure_week"]].dropna()
            if vals.empty:
                continue
            ci = (np.nan, np.nan)
            if vals["disclosure_week"].nunique() >= 2:
                dist = cluster_bootstrap(vals[col], vals["disclosure_week"], n_boot)
                ci = (float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5)))
            rows.append({group_col: name, "measure": col, "n": len(vals),
                         "weeks": vals["disclosure_week"].nunique(),
                         "mean": float(vals[col].mean()), "median": float(vals[col].median()),
                         "ci_low": ci[0], "ci_high": ci[1]})
    return pd.DataFrame(rows)


def fundamental_vs_technical(df: pd.DataFrame, score_col: str, technical_weak_col: str,
                             value_col: str = "car_xu100_20d") -> pd.DataFrame:
    """2x2: positive/negative fundamental change x weak/strong technical state at day -1."""
    d = df.dropna(subset=[score_col, technical_weak_col, value_col]).copy()
    d["fundamental"] = np.where(d[score_col] > 0, "positive", "negative")
    d["technical"] = np.where(d[technical_weak_col].astype(bool), "weak", "strong")
    return (d.groupby(["fundamental", "technical"])[value_col]
            .agg(["count", "mean", "median"]).reset_index())


def valuation_change(reactions: pd.DataFrame, metrics: pd.DataFrame, horizon: int = 20,
                     ) -> pd.DataFrame:
    """P/E and P/B at disclosure vs after `horizon` sessions (same report, moved price)."""
    m = reactions.merge(metrics[["ticker", "fiscal_period", "pe", "pb"]],
                        on=["ticker", "fiscal_period"], how="left")
    factor = 1 + m[f"ret_{horizon}d"]
    m["pe_after"] = m["pe"] * factor
    m["pb_after"] = m["pb"] * factor
    return m[["ticker", "fiscal_period", "pe", "pe_after", "pb", "pb_after"]]
