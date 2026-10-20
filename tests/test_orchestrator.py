import pytest
from conftest import make_tool_context

from bist_harness.agents.orchestrator import Orchestrator, fallback_explanation
from bist_harness.agents.specialists import AnalysisRequest, validate_tool_call
from bist_harness.harness.states import WORKFLOW, State
from bist_harness.llm import FakeLLM, LLMResponse, ToolCall
from bist_harness.memory.store import MemoryStore
from bist_harness.tools.service import ToolService

AS_OF = "2026-10-16"
REQ = AnalysisRequest(ticker="AKBNK", as_of=AS_OF, question="catch-up?")


@pytest.fixture(scope="module")
def service():
    return ToolService(make_tool_context())


def honest_llm():
    """Explains by quoting evidence statements verbatim with citations."""
    def respond(messages):
        prompt = messages[0].text
        lines = [ln for ln in prompt.splitlines() if ln.startswith("[E")]
        body = " ".join(f"{ln.split('] ', 1)[1]} [{ln[1:ln.index(']')]}]." for ln in lines[:3])
        return f"{body} Historical evidence only; no guarantee of future return."
    return FakeLLM(respond)


def reviewer(record):
    return "REJECT", "historical maximum drawdown is too high", None


reviewer.name = "test-reviewer"


def test_full_workflow_with_review_and_log(service):
    store = MemoryStore(":memory:")
    orch = Orchestrator(service, honest_llm(), store, reviewer, run_id="E")
    res = orch.run(REQ)
    assert res.trace == [s.value for s in WORKFLOW]
    assert not res.violations and not res.aborted
    rec = store.get_decision(res.analysis_id)
    assert rec["human_decision"] == "REJECT" and rec["reviewer"] == "test-reviewer"
    assert rec["agent_conclusion"] == rec["evidence_bundle"]["proposed_state"]
    assert rec["explanation_valid"] and not res.used_fallback
    assert rec["strategy_variant"] in ("B", "D") and rec["backtest_result"]["execution_lag"] == 1
    tools_used = {c["tool"] for c in rec["tool_calls"]}
    assert {"check_data_quality", "run_backtest", "build_evidence_bundle"} <= tools_used
    assert rec["layer_states"]["technical"]["st_state"] in ("bullish", "bearish")


def test_preview_backtests_not_in_committed_evidence(service):
    res = Orchestrator(service, honest_llm(), run_id="E").run(REQ)
    bundle = res.record.evidence_bundle
    backtest_items = [e for e in bundle.committed if e.layer == "backtest"]
    assert len(backtest_items) <= 1


def test_hallucinating_llm_falls_back_to_template(service):
    llm = FakeLLM(["The stock will rise 37.5% next month [E1].",
                   "Still 99.9% upside [E1]."])
    res = Orchestrator(service, llm, run_id="E").run(REQ)
    assert res.used_fallback and res.explanation_attempts == 2
    assert res.record.explanation.endswith("no guarantee of future return.")


def test_unknown_evidence_id_rejected_then_retry_succeeds(service):
    state = {"n": 0}

    def respond(messages):
        state["n"] += 1
        if state["n"] == 1:
            return "See [E99]."
        return honest_llm().responses(messages)

    res = Orchestrator(service, FakeLLM(respond), run_id="E").run(REQ)
    assert not res.used_fallback and res.explanation_attempts == 2


def test_hard_block_aborts_without_explanation(service, monkeypatch):
    original = service.check_data_quality

    def blocked(**kwargs):
        out = original(**kwargs)
        out.update(status="HARD_BLOCK",
                   hard_blocks=[{"code": "FUTURE_FUNDAMENTALS", "severity": "hard",
                                 "detail": "x"}])
        return out

    monkeypatch.setattr(service, "check_data_quality", blocked)
    llm = FakeLLM([])
    store = MemoryStore(":memory:")
    res = Orchestrator(service, llm, store, run_id="E").run(REQ)
    assert res.aborted and res.trace[-2:] == ["ABORTED", "LOG_AND_CLOSE"]
    assert "GENERATE_EXPLANATION" not in res.trace and llm.calls == []
    rec = store.get_decision(res.analysis_id)
    assert rec["agent_conclusion"] == "ANALYSIS_UNSAFE" and rec["explanation"] is None


def test_llm_tool_proposals_are_validated(service):
    def respond(messages):
        text = messages[-1].text or ""
        if "Current harness state: CALCULATE_TECHNICALS" in text:
            return LLMResponse(text="", tool_calls=[
                ToolCall("calculate_indicators", {"ticker": "AKBNK", "as_of": AS_OF}),
                ToolCall("run_backtest", {"variant": "A", "start": "2025-01-02", "end": AS_OF}),
                ToolCall("calculate_indicators", {"ticker": "AKBNK", "as_of": "2027-01-01"}),
            ], model="fake", thinking_level="low", latency_s=0)
        if "Current harness state" in text:
            return "done"
        return honest_llm().responses(messages)

    res = Orchestrator(service, FakeLLM(respond), propose_tools=True, run_id="C").run(REQ)
    reasons = [c.reason for c in res.tool_checks if not c.valid]
    assert res.invalid_tool_calls == 2
    assert any("not permitted" in r for r in reasons)
    assert any("after the analysis date" in r for r in reasons)
    assert not res.violations  # invalid calls never reached the tools


def test_validate_tool_call_rules():
    schemas = {"calculate_indicators": {"properties": {"ticker": {}, "as_of": {},
                                                       "analysis_id": {}},
                                        "required": ["ticker", "as_of"]}}
    ok = validate_tool_call(ToolCall("calculate_indicators", {"ticker": "AKBNK",
                                                              "as_of": AS_OF}),
                            State.CALCULATE_TECHNICALS, REQ, schemas, {"AKBNK"})
    assert ok.valid
    bad = validate_tool_call(ToolCall("calculate_indicators", {"ticker": "ASELS",
                                                               "as_of": AS_OF}),
                             State.CALCULATE_TECHNICALS, REQ, schemas, {"AKBNK"})
    assert not bad.valid and "scope" in bad.reason
    missing = validate_tool_call(ToolCall("calculate_indicators", {"ticker": "AKBNK"}),
                                 State.CALCULATE_TECHNICALS, REQ, schemas, {"AKBNK"})
    assert not missing.valid and "missing" in missing.reason


def test_fallback_explanation_cites_everything(service):
    res = Orchestrator(service, None, run_id="E").run(REQ)
    text = res.record.explanation
    for e in res.record.evidence_bundle.committed:
        assert f"[{e.id}]" in text
    assert fallback_explanation(res.record.evidence_bundle) == text


def test_public_explain_regenerates_verified_text(service):
    first = Orchestrator(service, honest_llm(), run_id="E").run(REQ)
    bundle = first.record.evidence_bundle
    text = Orchestrator(service, honest_llm(), run_id="R").explain(bundle, repeat_idx=1)
    assert "[E1]" in text and text.endswith("no guarantee of future return.")
    fallback = Orchestrator(service, None).explain(bundle)
    assert fallback.startswith("Analytical state")


def test_tool_rejecting_llm_arguments_counts_as_invalid_call(service):
    def respond(messages):
        text = messages[-1].text or ""
        if "Current harness state: RUN_PATTERN_AND_REVERSAL_ANALYSIS" in text:
            return LLMResponse(text="", tool_calls=[
                ToolCall("detect_reversal_events", {"ticker": "AKBNK",
                                                    "event_type": "oversold_rsi",
                                                    "as_of": AS_OF})],
                model="fake", thinking_level="low", latency_s=0)
        if "Current harness state" in text:
            return "done"
        return honest_llm().responses(messages)

    res = Orchestrator(service, FakeLLM(respond), propose_tools=True, run_id="C").run(REQ)
    bad = [c for c in res.tool_checks if not c.valid]
    assert len(bad) == 1 and "rejected" in bad[0].reason
    assert res.trace[-1] == "LOG_AND_CLOSE"
