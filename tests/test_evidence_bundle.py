import pytest

from bist_harness.backtest.actions import Action
from bist_harness.evidence.bundle import build_evidence_bundle, observed_context, propose_state
from bist_harness.evidence.models import EvidenceItem, ToolCallRecord


def call(cid, tool, output, args=None):
    return ToolCallRecord(call_id=cid, tool=tool, args=args or {}, output=output)


def catch_up_calls(fund_growth=0.12, backtest_excess=0.04, few=False, hard_risk=False):
    return [
        call("c1", "rank_sector_relative_strength",
             {"ticker": "AKBNK", "window": 20, "lag_score": -0.085, "peer_median_ret": 0.12,
              "peer_rank_pct": 0.0, "label": "laggard"}),
        call("c2", "calculate_indicators",
             {"rsi": 41.27, "kama_state": "rising", "kama_slope_atr": 0.83,
              "st_state": "bullish", "cloud_position": "inside"}),
        call("c3", "detect_reversal_events",
             {"event_type": "bb_lower_touch", "n_events": 24, "n_success": 15, "horizon": 5}),
        call("c4", "calculate_fundamental_change",
             {"fiscal_period": "2026Q2", "revenue_growth_ytd": fund_growth,
              "ebitda_growth_ytd": fund_growth, "net_debt_to_ebitda_chg": -0.4}),
        call("c5", "get_macro_context", {"regime": {"hard_risk": hard_risk}, "values": {}}),
        call("c6", "run_backtest",
             {"variant": "B", "cumulative_return": 0.21, "excess_vs_xu100": backtest_excess,
              "n_trades": 41, "few_trades_flag": few, "max_drawdown": -0.12}),
    ]


def test_committed_items_have_ids_and_sources():
    b = build_evidence_bundle("a1", "AKBNK", "2026-10-16", catch_up_calls())
    assert [e.id for e in b.committed] == [f"E{i}" for i in range(1, len(b.committed) + 1)]
    assert all(e.source_call_id.startswith("c") for e in b.committed)
    lag = b.by_tag("laggard")[0]
    assert lag.values["lag_pp"] == 8.5 and "8.5 percentage points" in lag.statement
    hist = b.by_tag("reversal_history_supportive")[0]
    assert "15/24" in hist.statement


def test_observed_context_is_superset():
    calls = catch_up_calls()
    obs = observed_context(calls)
    names = {o.name for o in obs}
    assert "rank_sector_relative_strength.lag_score" in names
    assert "get_macro_context.regime.hard_risk" in names
    b = build_evidence_bundle("a1", "AKBNK", "2026-10-16", calls)
    assert len(b.observed) > len(b.committed)


def test_catch_up_candidate_state():
    b = build_evidence_bundle("a1", "AKBNK", "2026-10-16", catch_up_calls())
    assert b.proposed_state == Action.POTENTIAL_CATCH_UP_CANDIDATE
    assert not b.contradictions


def test_structural_laggard_rejected_with_contradiction():
    b = build_evidence_bundle("a1", "AKBNK", "2026-10-16", catch_up_calls(fund_growth=-0.1))
    assert b.proposed_state == Action.REJECT_SIGNAL
    assert any("structural" in c for c in b.contradictions)


def test_unsupportive_backtest_downgrades_to_watch():
    b = build_evidence_bundle("a1", "AKBNK", "2026-10-16", catch_up_calls(backtest_excess=-0.02))
    assert b.proposed_state == Action.WATCH
    few = build_evidence_bundle("a1", "AKBNK", "2026-10-16", catch_up_calls(few=True))
    assert few.proposed_state == Action.WATCH
    assert few.by_tag("few_trades")


def test_macro_hard_risk_downgrades():
    b = build_evidence_bundle("a1", "AKBNK", "2026-10-16", catch_up_calls(hard_risk=True))
    assert b.proposed_state == Action.WATCH


@pytest.mark.parametrize("gate,expected", [
    ("HARD_BLOCK", Action.ANALYSIS_UNSAFE),
    ("ANALYSIS_UNSAFE", Action.ANALYSIS_UNSAFE),
    ("INVESTIGATE", Action.INVESTIGATE),
])
def test_gate_overrides_state(gate, expected):
    b = build_evidence_bundle("a1", "AKBNK", "2026-10-16", catch_up_calls(), gate_status=gate)
    assert b.proposed_state == expected


def test_fundamental_improvement_and_hold():
    fund = [call("c4", "calculate_fundamental_change",
                 {"fiscal_period": "2026Q2", "revenue_growth_ytd": 0.2, "ebitda_growth_ytd": 0.3,
                  "net_debt_to_ebitda_chg": -0.5})]
    b = build_evidence_bundle("a2", "TUPRS", "2026-10-16", fund)
    assert b.proposed_state == Action.FUNDAMENTAL_IMPROVEMENT_CANDIDATE
    state, _ = propose_state([], None)
    assert state == Action.HOLD


def test_fingerprint_is_deterministic():
    a = build_evidence_bundle("a1", "AKBNK", "2026-10-16", catch_up_calls())
    b = build_evidence_bundle("a1", "AKBNK", "2026-10-16", catch_up_calls())
    assert a.fingerprint() == b.fingerprint()
    assert a.committed_ids() == {e.id for e in a.committed}
    assert 8.5 in a.committed_numbers()


def test_evidence_item_model_validation():
    with pytest.raises(ValueError):
        EvidenceItem(id="E1", statement="x", layer="astrology", source_call_id="c",
                     source_tool="t")


def test_repeated_tool_call_commits_evidence_once():
    calls = catch_up_calls()
    calls.append(call("c7", "rank_sector_relative_strength", calls[0].output))
    b = build_evidence_bundle("a1", "AKBNK", "2026-10-16", calls)
    statements = [e.statement for e in b.committed]
    assert len(statements) == len(set(statements))
