from datetime import date

import pytest

from bist_harness.quality.gate import (
    FundamentalUse,
    GateInput,
    GateStatus,
    check_data_quality,
)

AS_OF = date(2026, 10, 16)


def clean(**kw) -> GateInput:
    base = dict(
        ticker="AKBNK", as_of=AS_OF, expected_symbol="AKBNK.IS", price_symbol="AKBNK.IS",
        price_status="OK", price_first_date=date(2020, 1, 2), price_last_date=AS_OF,
        price_coverage=1.0, lookahead_check="passed", backtest_execution_lag=1,
        backtest_lookahead_check="passed", news_events=5, historical_events=40,
        peer_tier="sector",
        fundamentals_used=[FundamentalUse(fiscal_period="2026Q2", period_end=date(2026, 6, 30),
                                          available_from=date(2026, 8, 10))],
    )
    base.update(kw)
    return GateInput(**base)


def test_clean_input_passes():
    res = check_data_quality(clean())
    assert res.status == GateStatus.PASS and not res.codes()
    assert len(res.checks) >= 10


# ------------------------------------------------------------------ hard blocks
def test_future_fundamentals_block():
    fut = FundamentalUse(fiscal_period="2026Q3", period_end=date(2026, 9, 30),
                         available_from=date(2026, 11, 5))
    res = check_data_quality(clean(fundamentals_used=[fut]))
    assert res.status == GateStatus.HARD_BLOCK and "FUTURE_FUNDAMENTALS" in res.codes()


def test_lookahead_signal_block():
    res = check_data_quality(clean(lookahead_check="failed"))
    assert res.status == GateStatus.HARD_BLOCK and "LOOKAHEAD_SIGNAL" in res.codes()


@pytest.mark.parametrize("kw", [
    {"price_symbol": "ASELS.IS"},
    {"price_status": "BLOCK"},
    {"price_last_date": None},
])
def test_broken_price_history_block(kw):
    res = check_data_quality(clean(**kw))
    assert res.status == GateStatus.HARD_BLOCK and "BROKEN_PRICE_HISTORY" in res.codes()


@pytest.mark.parametrize("kw", [
    {"price_last_date": date(2026, 9, 1)},
    {"price_first_date": date(2026, 7, 15)},
])
def test_period_mismatch_block(kw):
    res = check_data_quality(clean(**kw))
    assert res.status == GateStatus.HARD_BLOCK and "PERIOD_MISMATCH" in res.codes()


@pytest.mark.parametrize("kw", [
    {"backtest_execution_lag": 0},
    {"backtest_lookahead_check": "failed"},
])
def test_backtest_leakage_block(kw):
    res = check_data_quality(clean(**kw))
    assert res.status == GateStatus.HARD_BLOCK and "BACKTEST_LEAKAGE" in res.codes()


# ------------------------------------------------------------------ soft warnings
@pytest.mark.parametrize("kw,code", [
    ({"macro_warnings": ["MACRO_STALE:cpi_index"]}, "MACRO_UNAVAILABLE"),
    ({"news_events": 1}, "SPARSE_NEWS"),
    ({"transcript_quality": 0.4}, "LOW_TRANSCRIPT_QUALITY"),
    ({"historical_events": 9}, "FEW_HISTORICAL_EVENTS"),
    ({"peer_tier": "peer_too_small"}, "SMALL_PEER_GROUP"),
    ({"peer_tier": "sector_index", "peer_includes_self": True}, "SMALL_PEER_GROUP"),
])
def test_soft_warnings(kw, code):
    res = check_data_quality(clean(**kw))
    assert res.status == GateStatus.PASS_WITH_WARNINGS
    assert code in res.codes() and not res.hard_blocks


def test_missing_lookahead_check_is_a_warning():
    res = check_data_quality(clean(lookahead_check=None))
    assert "LOOKAHEAD_NOT_CHECKED" in res.codes()


# ------------------------------------------------------------------ status mapping
def test_many_warnings_make_analysis_unsafe():
    res = check_data_quality(clean(macro_warnings=["x"], news_events=0, transcript_quality=0.1,
                                   historical_events=3))
    assert res.status == GateStatus.ANALYSIS_UNSAFE


def test_low_price_coverage_is_unsafe():
    assert check_data_quality(clean(price_coverage=0.8)).status == GateStatus.ANALYSIS_UNSAFE


def test_missing_required_fundamentals_investigate():
    res = check_data_quality(clean(fundamentals_used=[], requires_fundamentals=True))
    assert res.status == GateStatus.INVESTIGATE


def test_contradictions_investigate():
    res = check_data_quality(clean(contradictions=["structural laggard"]))
    assert res.status == GateStatus.INVESTIGATE


def test_hard_block_dominates_everything():
    res = check_data_quality(clean(lookahead_check="failed", news_events=0,
                                   contradictions=["x"]))
    assert res.status == GateStatus.HARD_BLOCK
