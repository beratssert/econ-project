"""Scenario 2: weekday and multi-day calendar patterns.

Returns are close-to-close on adjusted prices. Sequences are defined on trading days and are
broken by multi-day closures (bayram). Every pattern is evaluated as a set of (date, ticker)
outcomes with date-clustered inference, reported before and after a round-trip cost, and
compared between the discovery (train) period and the held-out test period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_harness.research.stats import summarize_outcomes
from bist_harness.settings import CostModel

COST = CostModel().round_trip


def daily_returns(closes: dict[str, pd.Series]) -> pd.DataFrame:
    panel = pd.DataFrame(closes).sort_index()
    return panel / panel.shift(1) - 1


def forward_compound(returns: pd.DataFrame, k: int) -> pd.DataFrame:
    """Return from close t to close t+k (NaN at the right edge)."""
    growth = (1 + returns).rolling(k, min_periods=k).apply(np.prod, raw=True) - 1
    return growth.shift(-k)


def _stack(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    out = frame.stack(future_stack=True).rename(name).reset_index()
    out.columns = ["date", "ticker", name]
    return out


def _mask(calendar: pd.DataFrame, exclude_half_days: bool, exclude_post_holiday: bool):
    keep = pd.Series(True, index=calendar.index)
    if exclude_half_days:
        keep &= ~calendar["is_half_day"]
    if exclude_post_holiday:
        keep &= ~calendar["post_holiday"]
    return keep


def weekday_outcomes(
    returns: pd.DataFrame,
    calendar: pd.DataFrame,
    weekday: str,
    exclude_half_days: bool = False,
    exclude_post_holiday: bool = False,
) -> pd.DataFrame:
    """Weekday return minus the ticker's mean return on the other weekdays (same sample)."""
    cal = calendar.reindex(returns.index)
    keep = _mask(cal, exclude_half_days, exclude_post_holiday)
    r = returns[keep.values]
    is_day = cal.loc[keep.values, "weekday"] == weekday
    other_mean = r[~is_day.values].mean()
    excess = r[is_day.values] - other_mean
    return _stack(excess, "value").dropna()


def test_weekday_pattern(returns, calendar, weekday, alternative="two-sided", n_boot=1000,
                         **kwargs) -> dict:
    """H2.1/H2.2: is the mean return on `weekday` different from other days?"""
    out = weekday_outcomes(returns, calendar, weekday, **kwargs)
    s = summarize_outcomes(out["value"], out["date"], alternative, n_boot=n_boot)
    return {"pattern": f"weekday_{weekday}", **s.to_dict()}


test_weekday_pattern.__test__ = False  # domain function, not a pytest test


def _week_groups(calendar: pd.DataFrame) -> pd.core.groupby.DataFrameGroupBy:
    return calendar.groupby("week_id")


def mon_tue_wed_down_outcomes(returns: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """H2.3: in full five-day weeks with negative Mon, Tue and Wed, the Thu+Fri return."""
    cal = calendar.reindex(returns.index)
    rows = []
    for _, week in cal.groupby("week_id"):
        if list(week["weekday"]) != ["Mon", "Tue", "Wed", "Thu", "Fri"]:
            continue
        d = week.index
        first3 = returns.loc[d[:3]]
        thu_fri = (1 + returns.loc[d[3:5]]).prod() - 1
        cond = (first3 < 0).all()
        for t in returns.columns[cond.values]:
            if pd.notna(thu_fri[t]):
                rows.append({"date": d[2], "ticker": t, "value": thu_fri[t]})
    return pd.DataFrame(rows, columns=["date", "ticker", "value"])


def consecutive_down_outcomes(
    returns: pd.DataFrame, calendar: pd.DataFrame, n_down: int = 3, k: int = 2
) -> pd.DataFrame:
    """H2.4: after `n_down` consecutive down sessions (no closure inside), next k-day return."""
    cal = calendar.reindex(returns.index)
    brk = cal["sequence_break"].fillna(False).astype(bool)
    trigger = pd.DataFrame(False, index=returns.index, columns=returns.columns)
    for col in returns.columns:
        down = returns[col] < 0
        group = ((~down) | brk).cumsum()  # a closure starts a new run
        streak = down.astype(int).groupby(group).cumsum()
        trigger[col] = streak == n_down  # first session the run reaches n_down
    fwd = forward_compound(returns, k)
    return _stack(fwd.where(trigger), "value").dropna()


def large_down_outcomes(returns: pd.DataFrame, k: int = 1, sigma_window: int = 60,
                        mult: float = 2.0) -> pd.DataFrame:
    """H2.5: after a return below -mult * trailing sigma, the next k-day return."""
    sigma = returns.rolling(sigma_window, min_periods=sigma_window).std().shift(1)
    trigger = returns < -mult * sigma
    return _stack(forward_compound(returns, k).where(trigger), "value").dropna()


def friday_continuation_outcomes(returns: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """H2.6: +1 if Friday's return has the sign of the Mon-Thu return, else -1."""
    cal = calendar.reindex(returns.index)
    rows = []
    for _, week in cal.groupby("week_id"):
        if list(week["weekday"]) != ["Mon", "Tue", "Wed", "Thu", "Fri"]:
            continue
        d = week.index
        mon_thu = (1 + returns.loc[d[:4]]).prod() - 1
        fri = returns.loc[d[4]]
        for t in returns.columns:
            if pd.notna(fri[t]) and pd.notna(mon_thu[t]) and fri[t] != 0 and mon_thu[t] != 0:
                rows.append({"date": d[4], "ticker": t,
                             "value": 1.0 if np.sign(fri[t]) == np.sign(mon_thu[t]) else -1.0})
    return pd.DataFrame(rows, columns=["date", "ticker", "value"])


def monday_after_down_week_outcomes(returns: pd.DataFrame, calendar: pd.DataFrame,
                                    benchmark: pd.Series) -> pd.DataFrame:
    """H2.7: Monday excess return in weeks following a down XU100 week."""
    cal = calendar.reindex(returns.index)
    bench_ret = benchmark.pct_change().reindex(returns.index)
    weekly = (1 + bench_ret).groupby(cal["week_id"]).prod() - 1
    prev_down = weekly.shift(1) < 0
    excess = weekday_outcomes(returns, calendar, "Mon")
    week_of = cal["week_id"]
    excess["prev_week_down"] = excess["date"].map(week_of).map(prev_down)
    return excess[excess["prev_week_down"] == True].drop(columns="prev_week_down")  # noqa: E712


def detect_multiday_patterns(
    returns: pd.DataFrame,
    calendar: pd.DataFrame,
    benchmark: pd.Series | None = None,
) -> dict[str, pd.DataFrame]:
    """Outcome tables for the pre-registered multi-day patterns."""
    patterns = {
        "H2.3": mon_tue_wed_down_outcomes(returns, calendar),
        "H2.4": consecutive_down_outcomes(returns, calendar, 3, 2),
        "H2.5_1d": large_down_outcomes(returns, 1),
        "H2.5_3d": large_down_outcomes(returns, 3),
        "H2.6": friday_continuation_outcomes(returns, calendar),
    }
    if benchmark is not None:
        patterns["H2.7"] = monday_after_down_week_outcomes(returns, calendar, benchmark)
    return patterns


PATTERN_HORIZON = {"H2.3": 2, "H2.4": 2, "H2.5_1d": 1, "H2.5_3d": 3}

PATTERN_SPECS = {
    # id: (alternative, tradable)
    "H2.1": ("two-sided", False),
    "H2.2": ("two-sided", False),
    "H2.3": ("greater", True),
    "H2.4": ("greater", True),
    "H2.5_1d": ("greater", True),
    "H2.5_3d": ("greater", True),
    "H2.6": ("two-sided", False),
    "H2.7": ("less", False),
}


def _period(df: pd.DataFrame, period) -> pd.DataFrame:
    if period is None:
        return df
    lo, hi = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    return df[(df["date"] >= lo) & (df["date"] <= hi)]


def evaluate_calendar(
    returns: pd.DataFrame,
    calendar: pd.DataFrame,
    benchmark: pd.Series | None = None,
    period: tuple | None = None,
    n_boot: int = 1000,
    exclude_half_days: bool = False,
    exclude_post_holiday: bool = False,
    drift_adjusted: bool = False,
) -> pd.DataFrame:
    """One row per pre-registered calendar hypothesis for the given period.

    drift_adjusted: subtract each ticker's unconditional mean k-day return in the same period
    from the multi-day pattern outcomes (removes nominal-TRY drift).
    """
    outcomes = {
        "H2.1": weekday_outcomes(returns, calendar, "Mon", exclude_half_days,
                                 exclude_post_holiday),
        "H2.2": weekday_outcomes(returns, calendar, "Fri", exclude_half_days,
                                 exclude_post_holiday),
        **detect_multiday_patterns(returns, calendar, benchmark),
    }
    rows = []
    for pid, out in outcomes.items():
        alt, tradable = PATTERN_SPECS[pid]
        out = _period(out, period)
        if drift_adjusted and pid in PATTERN_HORIZON:
            fwd = forward_compound(returns, PATTERN_HORIZON[pid])
            fwd = fwd.loc[pd.Timestamp(period[0]):pd.Timestamp(period[1])] if period else fwd
            out = out.assign(value=out["value"] - out["ticker"].map(fwd.mean()))
        s = summarize_outcomes(out["value"], out["date"], alt, n_boot=n_boot)
        rows.append({
            "hypothesis": pid, "alternative": alt, **s.to_dict(),
            "mean_after_cost": s.mean - COST if tradable and s.n else np.nan,
        })
    return pd.DataFrame(rows)


def oos_stability(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compare discovery and held-out results: sign agreement and effect retention."""
    m = train.merge(test, on="hypothesis", suffixes=("_train", "_test"))
    m["same_sign"] = np.sign(m["mean_train"]) == np.sign(m["mean_test"])
    m["effect_retention"] = m["mean_test"] / m["mean_train"]
    return m[["hypothesis", "n_train", "mean_train", "p_cluster_bootstrap_train", "n_test",
              "mean_test", "p_cluster_bootstrap_test", "same_sign", "effect_retention"]]
