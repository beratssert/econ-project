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


# ---------------------------------------------------------------------------- weekday sequences
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri")
N_SIGN_PATTERNS = 2 ** len(WEEKDAYS)  # every up/down assignment of a five-day week


def _weekly_table(returns: pd.Series, calendar: pd.DataFrame) -> pd.DataFrame:
    """One row per full five-session week (Mon-Fri, no closure inside): daily returns."""
    cal = calendar.reindex(returns.index).dropna(subset=["week_id"])
    rows = []
    for _, week in cal.groupby("week_id"):
        if list(week["weekday"]) != list(WEEKDAYS):
            continue
        r = returns.loc[week.index]
        if r.isna().any():
            continue
        rows.append({"week_start": week.index[0], "week_end": week.index[-1],
                     **dict(zip(WEEKDAYS, r.values, strict=True))})
    return pd.DataFrame(rows)


def _sequence_period(weeks: pd.DataFrame, start, end, condition_days, condition_sign,
                     outcome_days, outcome_sign) -> dict:
    from bist_harness.research.stats import permutation_pvalue

    w = weeks[(weeks["week_start"] >= pd.Timestamp(start))
              & (weeks["week_end"] <= pd.Timestamp(end))]
    out: dict = {"start": pd.Timestamp(start).date().isoformat(),
                 "end": pd.Timestamp(end).date().isoformat(), "n_full_weeks": int(len(w))}
    if w.empty:
        out["warnings"] = ["NO_FULL_WEEKS"]
        return out
    sgn = 1.0 if condition_sign == "up" else -1.0
    cond = (w[list(condition_days)] * sgn > 0).all(axis=1)
    outcome = (1 + w[list(outcome_days)]).prod(axis=1) - 1
    osg = 1.0 if outcome_sign == "up" else -1.0
    hit = outcome * osg > 0
    c_out, rest = outcome[cond], outcome[~cond]
    out.update({
        "n_condition_weeks": int(cond.sum()),
        "n_pattern_realized": int((cond & hit).sum()),
        "realization_rate": _num(hit[cond].mean()) if cond.any() else None,
        "conditional": _summary(c_out),
        "unconditional": _summary(outcome),
        "unconditional_hit_rate": _num(hit.mean()),
        "diff_mean_vs_unconditional": _num(c_out.mean() - outcome.mean()) if cond.any()
        else None,
        "conditional_mean_after_cost": _num(c_out.mean() * osg - ROUND_TRIP) if cond.any()
        else None,
        "p_value_vs_other_weeks": _num(permutation_pvalue(c_out, rest, 2000, seed=0))
        if cond.sum() >= 2 and len(rest) >= 2 else None,
    })
    p = out["p_value_vs_other_weeks"]
    out["p_value_bonferroni"] = None if p is None else min(1.0, p * N_SIGN_PATTERNS)
    warnings = []
    if out["n_condition_weeks"] < MIN_EVENTS:
        warnings.append("FEW_OCCURRENCES")
    out["warnings"] = warnings
    return out


def weekday_sequence_study(
    returns: pd.Series,
    calendar: pd.DataFrame,
    condition_days: list[str],
    condition_sign: str,
    outcome_days: list[str],
    outcome_sign: str,
    is_period: tuple,
    oos_period: tuple | None = None,
) -> dict:
    """Weekly pattern 'condition days all <sign>, then outcome days <sign>' in and out of sample.

    The outcome is the compounded return of the outcome days in the same full week. It is
    compared with the same outcome in all other full weeks (unconditional) and tested by a
    permutation test; Bonferroni over the 32 possible up/down patterns of a week shows how much
    a pattern found by searching would have to beat chance.
    """
    days = [*condition_days, *outcome_days]
    if not condition_days or not outcome_days or any(d not in WEEKDAYS for d in days):
        raise ValueError(f"days must be among {WEEKDAYS}")
    if set(condition_days) & set(outcome_days):
        raise ValueError("condition and outcome days must differ")
    if WEEKDAYS.index(max(condition_days, key=WEEKDAYS.index)) >= \
            WEEKDAYS.index(min(outcome_days, key=WEEKDAYS.index)):
        raise ValueError("outcome days must come after the condition days")
    if condition_sign not in ("up", "down") or outcome_sign not in ("up", "down"):
        raise ValueError("signs must be 'up' or 'down'")
    weeks = _weekly_table(returns, calendar)
    pattern = (f"{'-'.join(condition_days)} {condition_sign}, then "
               f"{'-'.join(outcome_days)} {outcome_sign}")
    args = (condition_days, condition_sign, outcome_days, outcome_sign)
    out = {"pattern": pattern, "in_sample": _sequence_period(weeks, *is_period, *args),
           "cost_round_trip": ROUND_TRIP, "n_sign_patterns_in_family": N_SIGN_PATTERNS,
           "multiple_testing_note": "one of 32 possible up/down week patterns; a pattern found "
                                    "by searching needs Bonferroni p < 0.05"}
    if oos_period is not None:
        out["out_of_sample"] = _sequence_period(weeks, *oos_period, *args)
    out["verdict"] = _sequence_verdict(out)
    return out


def _sequence_verdict(out: dict) -> str:
    ins, oos = out["in_sample"], out.get("out_of_sample")

    def sig(period, level):
        p = period.get("p_value_vs_other_weeks")
        d = period.get("diff_mean_vs_unconditional")
        return p is not None and d is not None and p < level, d

    is_sig, is_d = sig(ins, 0.05)
    if ins.get("n_condition_weeks", 0) < 5:
        return "INSUFFICIENT_DATA"
    if oos is None:
        return "IN_SAMPLE_SIGNIFICANT" if is_sig else "NOT_SIGNIFICANT_IN_SAMPLE"
    oos_sig, oos_d = sig(oos, 0.10)
    if not is_sig:
        return "NOT_SIGNIFICANT_IN_SAMPLE"
    if oos.get("n_condition_weeks", 0) < 5:
        return "IN_SAMPLE_ONLY_OOS_INSUFFICIENT"
    if oos_d is not None and np.sign(oos_d) == np.sign(is_d) and oos_sig:
        return "PERSISTS_OUT_OF_SAMPLE"
    return "DID_NOT_PERSIST_OUT_OF_SAMPLE"


# ---------------------------------------------------------------------------- reversal events
CONDITION_DEFINITIONS = {
    "rsi_local_trough": "RSI(14) at or below 35 on the event day (RSI low zone)",
    "rsi_local_low": "RSI(14) at or below 35 on the event day",
    "volume_high": "volume regime high (volume z-score above its threshold)",
    "kama_flattening": "KAMA slope state flattening",
    "supertrend_bearish": "Supertrend direction bearish",
    "supertrend_bullish": "Supertrend direction bullish",
    "below_cloud": "close below the Ichimoku cloud",
    "above_cloud": "close above the Ichimoku cloud",
    "uptrend": "Supertrend direction bullish",
}


def _event_stats(ev: pd.DataFrame, horizons: tuple[int, ...]) -> dict:
    out = {"n_events": int(len(ev)), "horizons": {}}
    for h in horizons:
        s = ev[f"strength_{h}d"]
        done = s.dropna()
        raw = ev.loc[done.index, f"fwd_ret_{h}d"]
        rose = ev.loc[done.index, f"mfe_{h}d"] > 0 if f"mfe_{h}d" in ev else None
        out["horizons"][str(h)] = {
            "n_complete": int(len(done)), "n_incomplete": int(s.isna().sum()),
            "n_success": int((done > 0).sum()), "n_failure": int((done <= 0).sum()),
            "success_rate": _num((done > 0).mean()) if len(done) else None,
            "mean_strength": _num(done.mean()) if len(done) else None,
            "median_strength": _num(done.median()) if len(done) else None,
            "mean_return": _num(raw.mean()) if len(done) else None,
            "n_high_above_entry": int(rose.sum()) if rose is not None else None,
        }
    return out


def reversal_period_study(events: pd.DataFrame, event_type: str, start, end,
                          horizons: tuple[int, ...] = (1, 3, 5, 10),
                          condition_sets: list[list[str]] | None = None) -> dict:
    """Events of one type dated in [start, end]: counts, success/failure and strength per
    horizon, for all events and for each set of combined conditions.

    Strength is the direction-adjusted close-to-close return; success means strength > 0
    (for a lower-band touch: the close h sessions later is above the event close). Events whose
    window is not complete at the data cut-off are counted but excluded from the statistics.
    """
    from bist_harness.research.reversal_study import condition_mask

    for conds in condition_sets or []:
        if not isinstance(conds, (list, tuple)) or not all(isinstance(c, str) for c in conds):
            raise ValueError("condition_sets must be a list of lists of condition names, e.g. "
                             "[[\"rsi_local_trough\"], [\"volume_high\", \"st_bullish\"]]")
        unknown = [c for c in conds if c not in CONDITION_DEFINITIONS]
        if unknown:
            raise ValueError(f"unknown conditions {unknown}; use {sorted(CONDITION_DEFINITIONS)}")
    ev = events[(events["event_type"] == event_type)
                & (events["date"] >= pd.Timestamp(start))
                & (events["date"] <= pd.Timestamp(end))].reset_index(drop=True)
    out = {"event_type": event_type, "start": pd.Timestamp(start).date().isoformat(),
           "end": pd.Timestamp(end).date().isoformat(), "horizons_sessions": list(horizons),
           "all_events": _event_stats(ev, horizons), "condition_sets": []}
    longest = f"strength_{max(horizons)}d"
    incomplete = ev[ev[longest].isna()] if len(ev) else ev
    out["incomplete_event_dates"] = [d.date().isoformat() for d in incomplete["date"]]
    out["success_definition"] = ("direction-adjusted close-to-close return after h sessions "
                                 "is positive")
    warnings = []
    if out["all_events"]["n_events"] < MIN_EVENTS:
        warnings.append("FEW_EVENTS")
    for conds in condition_sets or []:
        mask = condition_mask(ev, list(conds)) if len(ev) else pd.Series(dtype=bool)
        stats = _event_stats(ev[mask] if len(ev) else ev, horizons)
        stats["conditions"] = list(conds)
        stats["definitions"] = {c: CONDITION_DEFINITIONS[c] for c in conds}
        out["condition_sets"].append(stats)
        if stats["n_events"] < 10:
            warnings.append(f"FEW_EVENTS:{'+'.join(conds)}")
    if len(incomplete):
        warnings.append("INCOMPLETE_FORWARD_WINDOWS_EXCLUDED")
    out["warnings"] = warnings
    return out


# ---------------------------------------------------------------------------- fundamentals
TYPICAL_MAX_DISCLOSURE_LAG_DAYS = 75  # KAP deadlines: ~50-70 days after quarter end (annual ~70)


def _quarter_label(ts: pd.Timestamp) -> str:
    return f"{ts.year}Q{(ts.month - 1) // 3 + 1}"


def expected_missing_quarters(available_periods: list[str], start, end) -> list[str]:
    """Fiscal quarters that were very likely disclosed inside [start, end] but are absent.

    A quarter counts when its typical disclosure window (quarter end + 30 to + 75 days) lies
    inside the range. This is an estimate from KAP deadlines, labelled as such.
    """
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    q_ends = pd.date_range(s - pd.Timedelta(days=TYPICAL_MAX_DISCLOSURE_LAG_DAYS), e,
                           freq="QE")
    out = []
    for q in q_ends:
        if q + pd.Timedelta(days=30) >= s and q + pd.Timedelta(
                days=TYPICAL_MAX_DISCLOSURE_LAG_DAYS) <= e:
            label = _quarter_label(q)
            if label not in available_periods:
                out.append(label)
    return out


def fundamental_period_study(
    changes: pd.DataFrame,
    closes: dict[str, pd.Series],
    benchmark: pd.Series,
    peer_groups: dict,
    ticker: str,
    start,
    end,
    horizons: tuple[int, ...] = (1, 5, 20),
    with_reaction: bool = True,
) -> dict:
    """Every report of `ticker` that became public in [start, end]: EBITDA margin and net
    debt/EBITDA with their changes and, optionally, the price reaction after the KAP disclosure.

    Day 0 is the first session whose close follows the disclosure (`available_from`). Returns
    run from the close of day -1 to the close of day +h; abnormal returns subtract XU100 and the
    median of the sector peer basket over the same window. A window that ends after the data
    cut-off is incomplete: its return is missing, never filled.
    """
    from bist_harness.research.fundamental_reaction import disclosure_event_returns

    rows = changes[(changes["ticker"] == ticker)
                   & (changes["available_from"] >= pd.Timestamp(start))
                   & (changes["available_from"] <= pd.Timestamp(end))].sort_values(
        "available_from")
    all_periods = changes.loc[changes["ticker"] == ticker, "fiscal_period"].tolist()
    reports = []
    for r in rows.itertuples():
        yoy = r.ebitda_margin_change if hasattr(r, "ebitda_margin_change") else np.nan
        lev = r.net_debt_to_ebitda_chg
        improving = None
        if pd.notna(yoy):
            improving = bool(yoy > 0 and (pd.isna(lev) or lev <= 0))
        reports.append({
            "fiscal_period": r.fiscal_period, "period_end": r.period_end,
            "kap_disclosure_ts": r.disclosure_ts, "available_from": r.available_from,
            "is_bank": bool(r.is_bank), "ebitda_margin": _num(r.ebitda_margin),
            "ebitda_margin_yoy_change": _num(yoy),
            "ebitda_margin_change_vs_prev_report": _num(r.ebitda_margin_chg),
            "net_debt_to_ebitda": _num(r.net_debt_to_ebitda),
            "net_debt_to_ebitda_change_vs_prev_report": _num(lev),
            "revenue_growth_ytd": _num(r.revenue_growth_ytd),
            "improving": improving})
    out = {"ticker": ticker, "start": pd.Timestamp(start).date().isoformat(),
           "end": pd.Timestamp(end).date().isoformat(), "n_reports": len(reports),
           "reports": reports,
           "improvement_definition": "EBITDA margin above the same period of the previous year "
                                     "and net debt/EBITDA not higher than in the previous report",
           "dataset_periods": all_periods,
           "expected_but_missing_quarters": expected_missing_quarters(all_periods, start, end),
           "coverage_note": "statements are entered for the TMS 29 consistent window "
                            f"({all_periods[0] if all_periods else 'none'} onward); earlier "
                            "disclosures are not in the dataset"}
    warnings = []
    if out["expected_but_missing_quarters"]:
        warnings.append("PERIODS_MISSING_FROM_DATASET")
    if reports and reports[0]["is_bank"]:
        warnings.append("BANK_EBITDA_RATIOS_NOT_MEANINGFUL")
    if with_reaction and reports:
        events = rows[["ticker", "fiscal_period", "available_from", "is_bank"]]
        react = disclosure_event_returns(events, closes, benchmark, peer_groups, horizons)
        react = react.set_index("fiscal_period")
        incomplete = []
        for rep in reports:
            fp = rep["fiscal_period"]
            rr = react.loc[fp] if fp in react.index else None
            rep["reaction"] = {}
            for h in horizons:
                vals = {k: (None if rr is None else _num(rr.get(f"{k}_{h}d")))
                        for k in ("ret", "car_xu100", "car_sector")}
                vals["complete"] = vals["ret"] is not None
                if not vals["complete"]:
                    incomplete.append(f"{fp}:{h}d")
                rep["reaction"][str(h)] = vals
        out["incomplete_windows"] = incomplete
        if incomplete:
            warnings.append("INCOMPLETE_REACTION_WINDOWS")
        groups = {}
        for label, flag in (("improving", True), ("not_improving", False)):
            sel = [r for r in reports if r["improving"] is flag]
            g = {"n": len(sel)}
            for h in horizons:
                vals = pd.Series([r["reaction"][str(h)]["car_xu100"] for r in sel], dtype=float)
                sec = pd.Series([r["reaction"][str(h)]["car_sector"] for r in sel], dtype=float)
                g[f"mean_car_xu100_{h}d"] = _num(vals.mean()) if vals.notna().any() else None
                g[f"mean_car_sector_{h}d"] = _num(sec.mean()) if sec.notna().any() else None
                g[f"n_complete_{h}d"] = int(vals.notna().sum())
            groups[label] = g
        out["improving_vs_not"] = groups
        out["causality_note"] = ("association over a handful of disclosures; not evidence that "
                                 "better statements cause price rises")
        if len(reports) < 10:
            warnings.append("FEW_DISCLOSURES")
    out["warnings"] = warnings
    return out


# ---------------------------------------------------------------------------- macro / FX
def _series_asof(frame: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.Series:
    """Daily series of the value known at each session close (publication-aligned)."""
    s = frame.sort_values(["available_from", "obs_date"]).groupby("available_from")[
        "value"].last()
    return s.reindex(sessions.union(s.index)).ffill().reindex(sessions)


def macro_period_summary(observations: dict[str, pd.DataFrame], sessions: pd.DatetimeIndex,
                         start, end) -> dict:
    """Values known at the first and last session of the period and the changes in between."""
    sess = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))]
    if len(sess) < 2:
        raise ValueError("the period needs at least two sessions")
    out = {"start_session": sess[0].date().isoformat(), "end_session": sess[-1].date().isoformat(),
           "series": {}}
    for name in ("usd_try", "eur_try", "policy_rate", "fed_upper"):
        frame = observations.get(name)
        if frame is None or frame.empty:
            continue
        s = _series_asof(frame, sess)
        if s.notna().sum() == 0:
            continue
        a, b = s.dropna().iloc[0], s.dropna().iloc[-1]
        entry = {"start_value": _num(a), "end_value": _num(b),
                 "max": _num(s.max()), "min": _num(s.min())}
        if name in ("usd_try", "eur_try"):
            entry["pct_change"] = _num(b / a - 1)
        else:
            entry["change_points"] = _num(b - a)
        out["series"][name] = entry
    pol = observations.get("policy_rate")
    if pol is not None and len(pol):
        d = pol[(pol["available_from"] >= sess[0]) & (pol["available_from"] <= sess[-1])]
        out["policy_rate_decisions"] = [
            {"effective": r.obs_date.date().isoformat(), "policy_rate": _num(r.value)}
            for r in d.sort_values("obs_date").itertuples()]
    cpi = observations.get("cpi_index")
    if cpi is not None and len(cpi):
        def yoy(at):
            known = cpi[cpi["available_from"] <= at].set_index("obs_date")["value"]
            if known.empty:
                return None, None
            last = known.index.max()
            base = last - pd.DateOffset(months=12)
            val = None if base not in known.index else (known[last] / known[base] - 1) * 100
            return _num(val), last.strftime("%Y-%m")
        y0, m0 = yoy(sess[0])
        y1, m1 = yoy(sess[-1])
        out["series"]["cpi_yoy_pct"] = {"start_value": y0, "start_month": m0,
                                        "end_value": y1, "end_month": m1}
    return out


def fx_stock_relationship(stock_close: pd.Series, usd: pd.Series, bench_close: pd.Series,
                          start, end) -> dict:
    """Historical co-movement of a stock with USD/TRY over [start, end] (sessions).

    Same-day daily returns, weekly (Friday-to-Friday) returns, and next-day returns after a
    USD/TRY rise, so a claim like 'the lira weakens, therefore the exporter rises' can be
    checked against what actually happened. Correlation is not causation.
    """
    df = pd.DataFrame({"stock": stock_close, "usd": usd, "xu100": bench_close}).loc[
        pd.Timestamp(start):pd.Timestamp(end)].dropna()
    if len(df) < 30:
        raise ValueError("fewer than 30 common sessions in the period")
    r = df.pct_change().dropna()
    up, down = r["usd"] > 0, r["usd"] < 0
    nxt = r["stock"].shift(-1)
    weekly = df.resample("W-FRI").last().pct_change().dropna()
    wup = weekly["usd"] > 0
    beta = r["stock"].cov(r["usd"]) / r["usd"].var() if r["usd"].var() > 0 else None
    out = {
        "start_session": df.index[0].date().isoformat(),
        "end_session": df.index[-1].date().isoformat(),
        "n_days": int(len(r)),
        "usd_try_pct_change": _num(df["usd"].iloc[-1] / df["usd"].iloc[0] - 1),
        "stock_pct_change": _num(df["stock"].iloc[-1] / df["stock"].iloc[0] - 1),
        "xu100_pct_change": _num(df["xu100"].iloc[-1] / df["xu100"].iloc[0] - 1),
        "daily_correlation": _num(r["stock"].corr(r["usd"])),
        "daily_beta_to_usd_try": _num(beta),
        "n_usd_up_days": int(up.sum()),
        "stock_mean_return_on_usd_up_days": _num(r.loc[up, "stock"].mean()),
        "stock_mean_return_on_usd_down_days": _num(r.loc[down, "stock"].mean()),
        "share_stock_up_on_usd_up_days": _num((r.loc[up, "stock"] > 0).mean()),
        "n_usd_up_days_stock_fell": int((r.loc[up, "stock"] < 0).sum()),
        "stock_mean_next_day_return_after_usd_up": _num(nxt[up].mean()),
        "share_stock_up_next_day_after_usd_up": _num((nxt[up].dropna() > 0).mean()),
        "n_weeks": int(len(weekly)),
        "weekly_correlation": _num(weekly["stock"].corr(weekly["usd"])),
        "n_usd_up_weeks": int(wup.sum()),
        "share_stock_up_in_usd_up_weeks": _num((weekly.loc[wup, "stock"] > 0).mean())
        if wup.any() else None,
        "share_stock_beat_xu100_in_usd_up_weeks": _num(
            (weekly.loc[wup, "stock"] > weekly.loc[wup, "xu100"]).mean()) if wup.any() else None,
        "note": "historical co-movement only; it does not show that a USD/TRY rise causes or "
                "guarantees a stock rise",
    }
    return out
