"""Small, parameterised studies behind the question-answering tool modes.

The pre-registered research modules answer fixed hypotheses over fixed windows. Questions in
the final test name their own peer groups, periods, patterns and conditions, so these functions
take them as arguments. They reuse the same conventions: outcomes are measured only when their
forward window is fully observed (otherwise counted as incomplete and excluded), events are
thinned so that windows do not overlap, and costs are the project's round-trip cost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_harness.research.stats import MIN_EVENTS
from bist_harness.settings import CostModel

ROUND_TRIP = CostModel().round_trip


def _num(x) -> float | None:
    return None if x is None or pd.isna(x) else float(x)


def _summary(values: pd.Series) -> dict:
    v = values.dropna()
    return {"n": int(len(v)), "mean": _num(v.mean()) if len(v) else None,
            "median": _num(v.median()) if len(v) else None}


# ---------------------------------------------------------------------------- catch-up
def catchup_backtest(
    closes: pd.DataFrame,
    start,
    end,
    window: int = 20,
    horizons: tuple[int, ...] = (5, 10, 20),
    min_gap: float = 0.03,
    cooldown: int | None = None,
    ticker: str | None = None,
    require_strong_sector: bool = False,
) -> dict:
    """Did past laggards of this peer group close their gap within each horizon?

    Signal at the close of day d: a member's `window`-session return is at least `min_gap`
    below the group median. Entry is the next close (d+1), so the signal never uses the price
    it is measured from. Outcome over h sessions: the member's forward return minus the
    median forward return of the other members (relative return). The gap is "closed" when the
    relative return is at least the size of the gap, "narrowed" when it is positive; a
    false positive is a signal after which the member kept underperforming (relative <= 0).
    Signals of the same member are thinned with a cooldown (default: the longest horizon).
    """
    closes = closes.sort_index().dropna(how="all")
    members = list(closes.columns)
    if len(members) < 2:
        raise ValueError("a peer group needs at least two members")
    cooldown = cooldown or max(horizons)
    ret_w = closes / closes.shift(window) - 1
    med_w = ret_w.median(axis=1)
    gap = ret_w.sub(med_w, axis=0)
    idx = closes.index
    in_range = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))
    last_pos = int(np.flatnonzero(idx <= pd.Timestamp(end))[-1])
    rows = []
    for t in members:
        if ticker is not None and t != ticker:
            continue
        others = [m for m in members if m != t]
        last_kept = -10 ** 9
        for pos in np.flatnonzero(in_range):
            g = gap[t].iloc[pos]
            if pd.isna(g) or g > -min_gap:
                continue
            strong = bool(med_w.iloc[pos] > 0)
            if require_strong_sector and not strong:
                continue
            if pos - last_kept < cooldown:
                continue
            last_kept = pos
            rec = {"date": idx[pos], "ticker": t, "gap": float(g),
                   "group_median_ret": float(med_w.iloc[pos]), "sector_strong": strong}
            for h in horizons:
                if pos + 1 + h > last_pos:  # entry at the next close, exit h sessions later
                    rec[f"rel_{h}d"] = np.nan
                    rec[f"raw_{h}d"] = np.nan
                    continue
                fwd = closes.iloc[pos + 1 + h] / closes.iloc[pos + 1] - 1
                rec[f"raw_{h}d"] = float(fwd[t])
                rec[f"rel_{h}d"] = float(fwd[t] - fwd[others].median())
            rows.append(rec)
    events = pd.DataFrame(rows)
    out: dict = {"strategy": "catch_up", "members": members, "ticker": ticker,
                 "start": pd.Timestamp(start).date().isoformat(),
                 "end": idx[last_pos].date().isoformat(), "window": window,
                 "min_gap": min_gap, "cooldown_sessions": cooldown,
                 "require_strong_sector": require_strong_sector,
                 "signal_definition": f"{window}-session return at least {min_gap:.4f} below the "
                                      "group median",
                 "outcome_definition": "return from the close after the signal over h "
                                       "sessions minus the median return of the other "
                                       "members; closed = relative return >= gap size",
                 "cost_round_trip": ROUND_TRIP, "n_signals": int(len(events)), "horizons": {}}
    warnings = []
    for h in horizons:
        if events.empty:
            out["horizons"][str(h)] = {"n_complete": 0, "n_incomplete": 0}
            continue
        done = events.dropna(subset=[f"rel_{h}d"])
        rel = done[f"rel_{h}d"]
        closed = rel >= done["gap"].abs()
        narrowed = rel > 0
        out["horizons"][str(h)] = {
            "n_complete": int(len(done)),
            "n_incomplete": int(events[f"rel_{h}d"].isna().sum()),
            "n_closed": int(closed.sum()),
            "closed_rate": _num(closed.mean()) if len(done) else None,
            "n_narrowed": int(narrowed.sum()),
            "hit_rate": _num(narrowed.mean()) if len(done) else None,
            "n_false_positive": int((~narrowed).sum()),
            "false_positive_rate": _num((~narrowed).mean()) if len(done) else None,
            "mean_rel": _num(rel.mean()) if len(done) else None,
            "median_rel": _num(rel.median()) if len(done) else None,
            "mean_raw_after_cost": _num((done[f"raw_{h}d"] - ROUND_TRIP).mean())
            if len(done) else None,
        }
        if 0 < len(done) < MIN_EVENTS:
            warnings.append(f"FEW_SIGNALS_{h}D")
        if len(done) == 0:
            warnings.append(f"NO_COMPLETE_SIGNALS_{h}D")
    if not events.empty:
        last = events.tail(5).copy()
        last["date"] = last["date"].dt.date.astype(str)
        out["recent_signals"] = last.to_dict("records")
        incomplete = events[events[[f"rel_{h}d" for h in horizons]].isna().any(axis=1)]
        out["incomplete_signal_dates"] = [d.date().isoformat() for d in incomplete["date"]]
    out["warnings"] = sorted(set(warnings))
    return out
