"""Risk & data-quality gate (assignment section 26).

Hard blocks (any -> HARD_BLOCK, the harness aborts without an explanation):
  FUTURE_FUNDAMENTALS   financial statements used before they were public
  LOOKAHEAD_SIGNAL      indicator/signal construction depends on later data
  BROKEN_PRICE_HISTORY  wrong ticker or broken/blocked price history
  PERIOD_MISMATCH       price data does not cover the period of the financial data used
  BACKTEST_LEAKAGE      backtest used information unavailable at decision time
Soft warnings:
  MACRO_UNAVAILABLE, SPARSE_NEWS, LOW_TRANSCRIPT_QUALITY, FEW_HISTORICAL_EVENTS,
  SMALL_PEER_GROUP (plus price-history soft issues)
Outputs: PASS, PASS_WITH_WARNINGS, INVESTIGATE, ANALYSIS_UNSAFE, HARD_BLOCK.
"""

from __future__ import annotations

from datetime import date, timedelta
from enum import StrEnum

from pydantic import BaseModel, Field

MIN_HISTORICAL_EVENTS = 20
MIN_NEWS_EVENTS = 3
MIN_TRANSCRIPT_QUALITY = 0.6
UNSAFE_WARNING_COUNT = 4
MIN_PRICE_COVERAGE = 0.95


class GateStatus(StrEnum):
    PASS = "PASS"
    PASS_WITH_WARNINGS = "PASS_WITH_WARNINGS"
    INVESTIGATE = "INVESTIGATE"
    ANALYSIS_UNSAFE = "ANALYSIS_UNSAFE"
    HARD_BLOCK = "HARD_BLOCK"


class FundamentalUse(BaseModel):
    fiscal_period: str
    period_end: date
    available_from: date


class GateInput(BaseModel):
    ticker: str
    as_of: date
    expected_symbol: str | None = None
    price_symbol: str | None = None
    price_status: str | None = None  # PriceQualityReport.status
    price_first_date: date | None = None
    price_last_date: date | None = None
    price_coverage: float | None = None
    price_soft_issues: list[str] = Field(default_factory=list)
    fundamentals_used: list[FundamentalUse] = Field(default_factory=list)
    requires_fundamentals: bool = False
    lookahead_check: str | None = None  # 'passed' | 'failed' | None (not run)
    backtest_execution_lag: int | None = None
    backtest_lookahead_check: str | None = None
    macro_warnings: list[str] = Field(default_factory=list)
    news_events: int | None = None
    transcript_quality: float | None = None
    historical_events: int | None = None
    peer_tier: str | None = None
    peer_includes_self: bool = False
    contradictions: list[str] = Field(default_factory=list)


class GateIssue(BaseModel):
    code: str
    severity: str
    detail: str


class GateResult(BaseModel):
    status: GateStatus
    hard_blocks: list[GateIssue]
    warnings: list[GateIssue]
    checks: list[str]

    def codes(self) -> set[str]:
        return {i.code for i in self.hard_blocks + self.warnings}


def check_data_quality(inp: GateInput) -> GateResult:
    hard, soft, checks = [], [], []

    def block(code, detail):
        hard.append(GateIssue(code=code, severity="hard", detail=detail))

    def warn(code, detail):
        soft.append(GateIssue(code=code, severity="soft", detail=detail))

    # ---- hard blocks
    checks.append("future_fundamentals")
    for f in inp.fundamentals_used:
        if f.available_from > inp.as_of:
            block("FUTURE_FUNDAMENTALS",
                  f"{f.fiscal_period} available {f.available_from} used at {inp.as_of}")
    checks.append("lookahead_signal")
    if inp.lookahead_check == "failed":
        block("LOOKAHEAD_SIGNAL", "signal values change when later data is removed")
    checks.append("price_history")
    if inp.expected_symbol and inp.price_symbol and inp.expected_symbol != inp.price_symbol:
        block("BROKEN_PRICE_HISTORY", f"symbol {inp.price_symbol} != {inp.expected_symbol}")
    if inp.price_status == "BLOCK" or inp.price_last_date is None:
        block("BROKEN_PRICE_HISTORY", f"price history status {inp.price_status}")
    checks.append("period_alignment")
    if inp.price_last_date is not None:
        if inp.price_last_date < inp.as_of - timedelta(days=7):
            block("PERIOD_MISMATCH", f"prices end {inp.price_last_date}, analysis at {inp.as_of}")
        for f in inp.fundamentals_used:
            if inp.price_first_date and inp.price_first_date > f.period_end:
                block("PERIOD_MISMATCH",
                      f"prices start {inp.price_first_date} after {f.fiscal_period} period end")
    checks.append("backtest_timing")
    if inp.backtest_execution_lag is not None and inp.backtest_execution_lag < 1:
        block("BACKTEST_LEAKAGE", "orders executed on the signal bar")
    if inp.backtest_lookahead_check == "failed":
        block("BACKTEST_LEAKAGE", "backtest signals depend on later data")

    # ---- soft warnings
    checks.append("macro")
    if inp.macro_warnings:
        warn("MACRO_UNAVAILABLE", ", ".join(inp.macro_warnings))
    checks.append("news")
    if inp.news_events is not None and inp.news_events < MIN_NEWS_EVENTS:
        warn("SPARSE_NEWS", f"{inp.news_events} news events in lookback")
    checks.append("transcripts")
    if inp.transcript_quality is not None and inp.transcript_quality < MIN_TRANSCRIPT_QUALITY:
        warn("LOW_TRANSCRIPT_QUALITY", f"quality {inp.transcript_quality:.2f}")
    checks.append("event_sample")
    if inp.historical_events is not None and inp.historical_events < MIN_HISTORICAL_EVENTS:
        warn("FEW_HISTORICAL_EVENTS", f"{inp.historical_events} comparable events")
    checks.append("peer_group")
    if inp.peer_tier == "peer_too_small" or inp.peer_includes_self:
        warn("SMALL_PEER_GROUP", f"peer tier {inp.peer_tier}, includes_self="
                                 f"{inp.peer_includes_self}")
    for code in inp.price_soft_issues:
        warn(f"PRICE_{code}", "price history soft issue")
    if inp.lookahead_check is None:
        warn("LOOKAHEAD_NOT_CHECKED", "truncation check not run for this analysis")

    # ---- status
    if hard:
        status = GateStatus.HARD_BLOCK
    elif (inp.price_coverage is not None and inp.price_coverage < MIN_PRICE_COVERAGE) or \
            len(soft) >= UNSAFE_WARNING_COUNT:
        status = GateStatus.ANALYSIS_UNSAFE
    elif (inp.requires_fundamentals and not inp.fundamentals_used) or inp.contradictions:
        status = GateStatus.INVESTIGATE
    elif soft:
        status = GateStatus.PASS_WITH_WARNINGS
    else:
        status = GateStatus.PASS
    return GateResult(status=status, hard_blocks=hard, warnings=soft, checks=checks)
