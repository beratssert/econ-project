import pytest

from bist_harness.evidence.bundle import build_evidence_bundle
from bist_harness.evidence.models import ToolCallRecord
from bist_harness.memory.decision_log import (
    DecisionRecord,
    log_decision,
    record_human_review,
    replay_analysis,
)
from bist_harness.memory.store import MemoryStore

SECTOR_OUT = {"ticker": "AKBNK", "window": 20, "lag_score": -0.085, "peer_median_ret": 0.12,
              "peer_rank_pct": 0.0}


def tools(drift=0.0):
    return {
        "rank_sector_relative_strength": lambda ticker, window: {
            **SECTOR_OUT, "lag_score": SECTOR_OUT["lag_score"] + drift},
        "get_macro_context": lambda as_of: {"regime": {"hard_risk": False}},
    }


def make_record(store):
    calls = [
        ToolCallRecord(call_id="c1", tool="rank_sector_relative_strength",
                       args={"ticker": "AKBNK", "window": 20}, output=SECTOR_OUT),
        ToolCallRecord(call_id="c2", tool="get_macro_context", args={"as_of": "2026-10-16"},
                       output={"regime": {"hard_risk": False}}),
    ]
    bundle = build_evidence_bundle("a1", "AKBNK", "2026-10-16", calls)
    rec = DecisionRecord(
        analysis_id="a1", ticker="AKBNK", sector="Banking", as_of="2026-10-16",
        market_data_period=("2020-01-02", "2026-10-16"),
        data_versions={"price:AKBNK": "abc123", "macro:policy_rate": "def456"},
        tool_calls=calls, workflow_trace=["START", "SELECT_UNIVERSE"],
        evidence_bundle=bundle, strategy_variant="B", gate_status="PASS",
        agent_conclusion=bundle.proposed_state, explanation="E1 shows a lag of 8.5 pp.",
        llm_model="gemini-3.8-flash", llm_thinking_level="low",
    )
    log_decision(store, rec)
    return rec


@pytest.fixture
def store():
    s = MemoryStore(":memory:")
    yield s
    s.close()


def test_decision_roundtrip_has_section_28_fields(store):
    make_record(store)
    rec = store.get_decision("a1")
    for key in ("ticker", "sector", "as_of", "market_data_period", "data_versions",
                "tool_calls", "layer_states", "news_speech_sources", "evidence_bundle",
                "strategy_variant", "backtest_result", "gate_status", "agent_conclusion",
                "explanation", "human_decision", "human_reason"):
        assert key in rec, key
    assert rec["evidence_bundle"]["committed"][0]["id"] == "E1"


def test_temporal_versions_recorded(store):
    make_record(store)
    versions = store.versions(kind="price")
    assert versions[0]["key"] == "AKBNK" and versions[0]["version"] == "abc123"


def test_human_review_rules(store):
    make_record(store)
    with pytest.raises(ValueError):
        record_human_review(store, "a1", "REJECT", "  ", "HBS")
    with pytest.raises(ValueError):
        record_human_review(store, "a1", "MODIFY", "drawdown", "HBS")
    with pytest.raises(ValueError):
        record_human_review(store, "a1", "BUY", "x", "HBS")
    record_human_review(store, "a1", "REJECT", "historical maximum drawdown is too high", "HBS")
    rec = store.get_decision("a1")
    assert rec["human_decision"] == "REJECT" and rec["reviewed_at"]
    assert store.similar_cases("AKBNK")[0]["analysis_id"] == "a1"


def test_procedural_memory_versions(store):
    assert store.set_procedure("workflow", ["START", "LOG_AND_CLOSE"]) == 1
    assert store.set_procedure("workflow", ["START", "X", "LOG_AND_CLOSE"]) == 2
    value, version = store.get_procedure("workflow")
    assert version == 2 and value[1] == "X"


def test_list_decisions_filters(store):
    make_record(store)
    assert len(store.list_decisions(ticker="AKBNK")) == 1
    assert store.list_decisions(ticker="THYAO") == []


def test_deterministic_replay_matches(store):
    rec = make_record(store)
    report = replay_analysis(store, "a1", tools())
    assert report.tool_outputs_match and report.bundle_match and report.conclusion_match
    assert report.explanation == rec.explanation


def test_replay_detects_changed_tool_output(store):
    make_record(store)
    report = replay_analysis(store, "a1", tools(drift=0.01))
    assert not report.tool_outputs_match
    assert report.mismatched_calls == ["c1:rank_sector_relative_strength"]
    assert not report.bundle_match


def test_regenerate_mode_uses_new_explanation(store):
    make_record(store)
    report = replay_analysis(store, "a1", tools(), mode="regenerate",
                             explain=lambda b: f"regenerated {b.proposed_state}")
    assert report.explanation.startswith("regenerated")


def test_replay_missing_tool_and_unknown_id(store):
    make_record(store)
    report = replay_analysis(store, "a1", {"get_macro_context": tools()["get_macro_context"]})
    assert "c1:rank_sector_relative_strength:missing" in report.mismatched_calls
    with pytest.raises(KeyError):
        replay_analysis(store, "nope", tools())


def test_file_backed_store(tmp_path):
    s = MemoryStore(tmp_path / "m.sqlite")
    make_record(s)
    s.close()
    again = MemoryStore(tmp_path / "m.sqlite")
    assert again.get_decision("a1")["ticker"] == "AKBNK"
    again.close()
