"""Scenario 3: technical reversal statistics.

Works on the event table produced by detect_reversal_events + calculate_reversal_strength
(any number of tickers). Every statistic thins events to non-overlapping windows per ticker and
event type, and uses date-clustered inference. Bearish events count a price drop as success.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_harness.events.reversal import non_overlapping
from bist_harness.indicators.core import rolling_percentile_rank, sma
from bist_harness.research.stats import permutation_pvalue, summarize_outcomes


def market_regimes(benchmark_close: pd.Series) -> pd.DataFrame:
    """XU100 trend (close vs 50-day SMA) and volatility (20-day vol trailing percentile)."""
    trend = np.where(benchmark_close > sma(benchmark_close, 50), "rising", "falling")
    vol20 = benchmark_close.pct_change().rolling(20, min_periods=20).std()
    rank = rolling_percentile_rank(vol20, 252, 60)
    out = pd.DataFrame({
        "market_trend": pd.Series(trend, index=benchmark_close.index, dtype=object)
        .where(sma(benchmark_close, 50).notna()),
        "market_vol": pd.Series(np.where(rank >= 0.5, "high_vol", "low_vol"),
                                index=benchmark_close.index, dtype=object).where(rank.notna()),
    })
    out.index.name = "date"
    return out


def add_market_adjusted_strength(events: pd.DataFrame, benchmark_close: pd.Series,
                                 horizons=(1, 3, 5, 10)) -> pd.DataFrame:
    """abn_strength_h = (stock fwd return - XU100 fwd return over the same window) x direction.

    Removes the common nominal-TRY drift (high inflation) that otherwise flatters bullish
    events and penalizes bearish ones.
    """
    out = events.copy()
    sign = _sign(out["direction"])
    for h in horizons:
        bench_fwd = (benchmark_close.shift(-h) / benchmark_close - 1)
        b = out["date"].map(bench_fwd)
        out[f"abn_strength_{h}d"] = (out[f"fwd_ret_{h}d"] - b) * sign
    return out


def _sign(direction: pd.Series) -> np.ndarray:
    return np.where(direction == "bearish", -1.0, 1.0)


def _period(events: pd.DataFrame, period) -> pd.DataFrame:
    if period is None:
        return events
    lo, hi = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    return events[(events["date"] >= lo) & (events["date"] <= hi)]


def band_summary(events: pd.DataFrame, horizons=(1, 3, 5, 10), period=None) -> pd.DataFrame:
    """Counts, bounce/failure and average/median strength per event type and horizon."""
    events = _period(events, period)
    rows = []
    for et, grp in events.groupby("event_type"):
        for h in horizons:
            col = f"strength_{h}d" if f"strength_{h}d" in grp else f"fwd_ret_{h}d"
            g = non_overlapping(grp, h)
            vals = g[col] if col.startswith("strength") else g[col] * _sign(g["direction"])
            vals = vals.dropna()
            rows.append({
                "event_type": et, "direction": grp["direction"].iloc[0], "horizon": h,
                "raw_events": len(grp), "events": len(vals),
                "bounces": int((vals > 0).sum()), "failures": int((vals <= 0).sum()),
                "bounce_rate": float((vals > 0).mean()) if len(vals) else np.nan,
                "mean_strength": float(vals.mean()) if len(vals) else np.nan,
                "median_strength": float(vals.median()) if len(vals) else np.nan,
                "mean_mfe": float(g[f"mfe_{h}d"].mean()) if f"mfe_{h}d" in g else np.nan,
                "mean_mae": float(g[f"mae_{h}d"].mean()) if f"mae_{h}d" in g else np.nan,
            })
    return pd.DataFrame(rows)


def condition_mask(events: pd.DataFrame, conditions: list[str]) -> pd.Series:
    """Boolean mask for named market-state conditions at the event date."""
    checks = {
        "rsi_local_trough": events["rsi_state"] == "local_low",
        "rsi_local_low": events["rsi_state"] == "local_low",
        "volume_high": events["volume_regime"] == "high",
        "kama_flattening": events["kama_state"] == "flattening",
        "supertrend_bearish": events["st_state"] == "bearish",
        "supertrend_bullish": events["st_state"] == "bullish",
        "below_cloud": events["cloud_position"] == "below",
        "above_cloud": events["cloud_position"] == "above",
        "uptrend": events["st_state"] == "bullish",
    }
    mask = pd.Series(True, index=events.index)
    for c in conditions:
        mask &= checks[c].fillna(False)
    return mask


def single_vs_combined(
    events: pd.DataFrame, event_type: str, conditions: list[str], horizon: int = 5,
    period=None, n_perm: int = 2000, alternative: str = "greater", measure: str = "strength",
) -> pd.DataFrame:
    """Compare the single-indicator event with the same event under combined conditions."""
    ev = non_overlapping(_period(events[events["event_type"] == event_type], period), horizon)
    col = f"{measure}_{horizon}d" if f"{measure}_{horizon}d" in ev else f"fwd_ret_{horizon}d"
    ev = ev.dropna(subset=[col])
    mask = condition_mask(ev, conditions)
    rows = []
    for name, sub in (("single", ev), ("combined", ev[mask]), ("single_without", ev[~mask])):
        s = summarize_outcomes(sub[col], sub["date"], "greater", n_boot=500)
        rows.append({"variant": name, "conditions": "+".join(conditions) if name != "single"
                     else "", **s.to_dict()})
    out = pd.DataFrame(rows)
    out.attrs["p_combined_vs_rest"] = permutation_pvalue(ev.loc[mask, col], ev.loc[~mask, col],
                                                         n_perm, alternative=alternative)
    return out


def regime_breakdown(events: pd.DataFrame, regimes: pd.DataFrame, horizon: int = 5,
                     period=None) -> pd.DataFrame:
    ev = _period(events, period).merge(regimes, left_on="date", right_index=True, how="left")
    rows = []
    for regime_col in ("market_trend", "market_vol"):
        for (et, reg), grp in ev.groupby(["event_type", regime_col]):
            g = non_overlapping(grp, horizon)
            col = f"strength_{horizon}d" if f"strength_{horizon}d" in g else f"fwd_ret_{horizon}d"
            vals = g[col].dropna()
            rows.append({"event_type": et, "regime_type": regime_col, "regime": reg,
                         "events": len(vals),
                         "bounce_rate": float((vals > 0).mean()) if len(vals) else np.nan,
                         "mean_strength": float(vals.mean()) if len(vals) else np.nan})
    return pd.DataFrame(rows)


REVERSAL_HYPOTHESES = {
    "H3.1": {"event": "bb_lower_touch", "horizons": (1, 3, 5, 10)},
    "H3.4": {"event": "bb_middle_test_from_above", "horizons": (3, 5)},
    "H3.5": {"event": "bb_upper_touch", "horizons": (1, 3, 5, 10)},
    "H3.6a": {"event": "rsi_local_trough", "horizons": (5,)},
    "H3.6b": {"event": "rsi_local_peak", "horizons": (5,)},
    "H3.7": {"event": "st_flip_bullish", "horizons": (5, 10)},
    "H3.8": {"event": "kama_cross_up", "horizons": (5, 10)},
    "H3.9": {"event": "ichimoku_breakout_up", "horizons": (5, 10)},
    "H3.10": {"event": "support_touch", "horizons": (3, 5)},
}


def evaluate_reversal(events: pd.DataFrame, period=None, n_boot: int = 1000,
                      measure: str = "strength") -> pd.DataFrame:
    """One row per (hypothesis, horizon): direction-adjusted strength > 0 ?

    measure='abn_strength' uses market-adjusted strength (see add_market_adjusted_strength).
    """
    ev = _period(events, period)
    rows = []
    for hid, spec in REVERSAL_HYPOTHESES.items():
        grp = ev[ev["event_type"] == spec["event"]]
        for h in spec["horizons"]:
            g = non_overlapping(grp, h)
            col = f"{measure}_{h}d" if f"{measure}_{h}d" in g else f"fwd_ret_{h}d"
            if col not in g:
                continue
            vals = g[col] if col != f"fwd_ret_{h}d" else g[col] * _sign(g["direction"])
            s = summarize_outcomes(vals, g["date"], "greater", n_boot=n_boot)
            rows.append({"hypothesis": hid, "event_type": spec["event"], "horizon": h,
                         "raw_events": len(grp), **s.to_dict()})
    combos = (
        ("H3.2", "bb_lower_touch", ["rsi_local_trough", "volume_high", "kama_flattening"],
         "greater"),
        ("H3.3", "bb_lower_touch", ["supertrend_bearish", "below_cloud"], "less"),
    )
    for hid, et, conds, alt in combos:
        comp = single_vs_combined(ev, et, conds, 5, alternative=alt, measure=measure)
        combined = comp.set_index("variant").loc["combined"]
        stats_cols = {k: combined[k] for k in comp.columns if k not in ("variant", "conditions")}
        rows.append({"hypothesis": hid, "event_type": f"{et}+{'+'.join(conds)}", "horizon": 5,
                     **stats_cols,
                     # combined vs remaining events of the same type (permutation test)
                     "p_cluster_bootstrap": comp.attrs["p_combined_vs_rest"]})
    return pd.DataFrame(rows)
