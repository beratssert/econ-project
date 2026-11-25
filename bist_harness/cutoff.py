"""Hard analysis-date cut-off for question answering.

The data are frozen on DATA_FREEZE_DATE, but questions are answered as of ANALYSIS_DATE
(2026-09-10). Instead of trusting every tool to respect `as_of`, the dataset itself is cut:
prices, benchmark and sector indices, the trading calendar, macro observations, news and
financial statements that were not public by the close of the cut-off date are removed before
any tool runs. Forward-looking windows that would need later prices therefore come out as
missing (NaN) and are reported as incomplete, never filled.
"""

from __future__ import annotations

import dataclasses
from datetime import date

import pandas as pd

from bist_harness.pipeline import ResearchDataset


def _ts(cutoff: date | str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(cutoff).normalize()


def cut_frame(df: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Rows of a date-indexed frame on or before the cut-off, with attrs kept and annotated."""
    out = df.loc[df.index <= _ts(cutoff)].copy()
    out.attrs = dict(df.attrs)
    meta = dict(out.attrs.get("metadata", {}))
    if meta:
        meta["analysis_cutoff"] = _ts(cutoff).date().isoformat()
        out.attrs["metadata"] = meta
    return out


def cut_available(df: pd.DataFrame | None, cutoff, column: str = "available_from"
                  ) -> pd.DataFrame | None:
    """Rows whose `column` timestamp is on or before the cut-off (point-in-time tables)."""
    if df is None or df.empty or column not in df:
        return df
    return df[pd.to_datetime(df[column]) <= _ts(cutoff)].copy()


def truncate_dataset(ds: ResearchDataset, cutoff) -> ResearchDataset:
    """A copy of the research dataset that ends at the cut-off session."""
    t = _ts(cutoff)
    prices = {k: cut_frame(v, t) for k, v in ds.prices.items()}
    quality = {}
    for k, rep in ds.quality.items():
        last = prices[k].index.max().date() if k in prices and len(prices[k]) else (
            min(rep.last_date, t.date()) if rep.last_date else None)
        rows = len(prices[k]) if k in prices else rep.rows
        quality[k] = dataclasses.replace(rep, last_date=last, rows=rows)
    return ResearchDataset(
        universe=ds.universe,
        calendar=ds.calendar.loc[ds.calendar.index <= t].copy(),
        prices=prices,
        benchmark=cut_frame(ds.benchmark, t),
        quality=quality,
        peer_groups=ds.peer_groups,
        unavailable=dict(ds.unavailable),
        index_prices={k: cut_frame(v, t) for k, v in ds.index_prices.items()},
        include_sr=ds.include_sr,
    )


def truncate_macro(observations: dict[str, pd.DataFrame], cutoff) -> dict[str, pd.DataFrame]:
    """Macro observations that were published (available) by the cut-off."""
    return {k: cut_available(v, cutoff) for k, v in observations.items()}


def cut_context(ctx, cutoff):
    """A ToolContext that only contains information public by the cut-off close.

    Fundamental metrics and changes are per report and only look backwards (a change compares
    a report with the previous one), so filtering their rows by `available_from` is exact.
    """
    from bist_harness.tools.service import ToolContext

    t = _ts(cutoff)
    speech = ctx.speech_claims
    if speech is not None and not speech.empty and "published_ts" in speech:
        published = pd.to_datetime(speech["published_ts"], utc=True).dt.tz_localize(None)
        speech = speech[published.dt.normalize() <= t].copy()
    return ToolContext(
        dataset=truncate_dataset(ctx.dataset, t),
        fundamentals=cut_available(ctx.fundamentals, t),
        fundamental_changes=cut_available(ctx.fundamental_changes, t),
        macro_observations=truncate_macro(ctx.macro_observations, t),
        macro_config=ctx.macro_config,
        news=cut_available(ctx.news, t),
        speech_claims=speech,
        priority_tickers=ctx.priority_tickers,
        analysis_date=t.date(),
    )
