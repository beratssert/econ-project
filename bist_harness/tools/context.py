"""Assemble the frozen ToolContext from all data layers."""

from __future__ import annotations

import pandas as pd

from bist_harness.cutoff import cut_context
from bist_harness.data.fundamental_metrics import (
    calculate_quarterly_changes,
    get_fundamental_metrics,
)
from bist_harness.data.fundamentals import align_financial_disclosure_dates, load_fundamentals
from bist_harness.data.macro import load_macro_config, load_macro_observations
from bist_harness.data.news import extract_news_events, load_news_events
from bist_harness.pipeline import build_dataset
from bist_harness.settings import analysis_date
from bist_harness.tools.service import ToolContext
from bist_harness.universe import fundamental_priority


def fundamentals_for(dataset, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if raw.empty:
        return raw, raw
    aligned = align_financial_disclosure_dates(raw, dataset.calendar.index)
    closes = {t: df["close"] for t, df in dataset.prices.items()}
    metrics = get_fundamental_metrics(aligned, closes)
    return metrics, calculate_quarterly_changes(metrics)


def load_tool_context(**market_kwargs) -> ToolContext:
    ds = build_dataset(**market_kwargs)
    metrics, changes = fundamentals_for(ds, load_fundamentals())
    macro_config = load_macro_config()
    try:
        macro = load_macro_observations(ds.calendar.index, macro_config)
    except Exception:  # missing keys -> context with warnings instead of a crash
        macro = {}
    news_raw = load_news_events()
    news = extract_news_events(news_raw, ds.universe, ds.calendar.index) if len(news_raw) \
        else None
    return ToolContext(dataset=ds, fundamentals=metrics, fundamental_changes=changes,
                       macro_observations=macro, macro_config=macro_config, news=news,
                       priority_tickers=fundamental_priority())


def load_qa_context(cutoff=None, **market_kwargs) -> ToolContext:
    """Tool context cut at the analysis date (default ANALYSIS_DATE, 2026-09-10)."""
    return cut_context(load_tool_context(**market_kwargs), cutoff or analysis_date())
