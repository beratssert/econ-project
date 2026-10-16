"""Borsa Istanbul trading calendar (XIST) with holiday-aware labels.

Labels support calendar research: half days (e.g. bayram eves, 28 October), weeks shortened by
holidays, the first session after a multi-day closure, and calendar gaps that break
"consecutive trading day" sequences.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache

import exchange_calendars as xc
import pandas as pd

from bist_harness.settings import DATA_FREEZE_DATE, PRICE_START

MAX_SEQUENCE_GAP_DAYS = 3  # a normal weekend gap; larger gaps break day sequences


@lru_cache(maxsize=4)
def _calendar(start: date, end: date):
    return xc.get_calendar("XIST", start=start.isoformat(), end=end.isoformat())


def trading_sessions(start: date = PRICE_START, end: date = DATA_FREEZE_DATE) -> pd.DatetimeIndex:
    cal = _calendar(PRICE_START if start >= PRICE_START else start, max(end, DATA_FREEZE_DATE))
    return pd.DatetimeIndex(cal.sessions_in_range(start.isoformat(), end.isoformat()))


def half_days(start: date = PRICE_START, end: date = DATA_FREEZE_DATE) -> pd.DatetimeIndex:
    cal = _calendar(PRICE_START if start >= PRICE_START else start, max(end, DATA_FREEZE_DATE))
    early = pd.DatetimeIndex(cal.early_closes)
    return early[(early >= pd.Timestamp(start)) & (early <= pd.Timestamp(end))]


def annotate_calendar(
    sessions: pd.DatetimeIndex, half_day_set: pd.DatetimeIndex | None = None
) -> pd.DataFrame:
    """Calendar labels for each session in `sessions` (assumed sorted, tz-naive)."""
    idx = pd.DatetimeIndex(sessions)
    half = set(half_day_set if half_day_set is not None else [])
    gap = pd.Series(idx, index=idx).diff().dt.days
    iso = idx.isocalendar()
    week_id = (iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)).values
    df = pd.DataFrame(
        {
            "weekday": idx.day_name().str[:3],
            "weekday_num": idx.weekday,
            "week_id": week_id,
            "gap_days": gap.values,
            "is_half_day": [d in half for d in idx],
        },
        index=idx,
    )
    df["week_sessions"] = df.groupby("week_id")["weekday"].transform("size")
    df["is_short_week"] = df["week_sessions"] < 5
    df["post_holiday"] = df["gap_days"] > MAX_SEQUENCE_GAP_DAYS
    # Breaks a run of consecutive trading days (e.g. a bayram closure inside the sequence).
    df["sequence_break"] = df["post_holiday"]
    df.index.name = "date"
    return df


def xist_calendar(start: date = PRICE_START, end: date = DATA_FREEZE_DATE) -> pd.DataFrame:
    return annotate_calendar(trading_sessions(start, end), half_days(start, end))
