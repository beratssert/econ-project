import pytest

from bist_harness.harness.states import (
    MANDATORY,
    TOOL_PERMISSIONS,
    WORKFLOW,
    HarnessStateMachine,
    State,
    ToolPermissionError,
    TransitionError,
    allowed_next,
    procedural_spec,
)
from bist_harness.tools.service import ToolService

PDF_STATES = [
    "START", "SELECT_UNIVERSE", "LOAD_MARKET_DATA", "CHECK_DATA_QUALITY",
    "CALCULATE_TECHNICALS", "RUN_SECTOR_RELATIVE_ANALYSIS",
    "RUN_PATTERN_AND_REVERSAL_ANALYSIS", "LOAD_FUNDAMENTALS", "LOAD_MACRO_CONTEXT",
    "LOAD_NEWS_AND_SPEECH_CONTEXT", "BUILD_EVIDENCE", "PREVIEW_STRATEGIES", "RUN_BACKTEST",
    "RISK_GATE", "GENERATE_EXPLANATION", "HUMAN_REVIEW", "LOG_AND_CLOSE",
]


def run_to(sm: HarnessStateMachine, target: State):
    while sm.state is not target:
        sm.advance(WORKFLOW[WORKFLOW.index(sm.state) + 1])


def test_workflow_matches_assignment_exactly():
    assert [s.value for s in WORKFLOW] == PDF_STATES
    assert State.ABORTED not in WORKFLOW


def test_every_tool_permitted_somewhere_and_only_known_tools():
    permitted = set().union(*TOOL_PERMISSIONS.values())
    assert permitted == set(ToolService.TOOL_NAMES)
    assert TOOL_PERMISSIONS[State.GENERATE_EXPLANATION] == frozenset()


def test_full_happy_path():
    sm = HarnessStateMachine("a1")
    run_to(sm, State.LOG_AND_CLOSE)
    assert sm.finished and sm.trace() == PDF_STATES and not sm.violations


def test_skipping_a_state_is_rejected():
    sm = HarnessStateMachine("a1")
    sm.advance(State.SELECT_UNIVERSE)
    with pytest.raises(TransitionError):
        sm.advance(State.CALCULATE_TECHNICALS)  # skips LOAD_MARKET_DATA / quality check
    assert sm.state is State.SELECT_UNIVERSE
    assert sm.violations[0]["kind"] == "invalid_transition"


def test_tool_permissions_enforced():
    sm = HarnessStateMachine("a1")
    run_to(sm, State.CALCULATE_TECHNICALS)
    assert sm.authorize("calculate_indicators")
    with pytest.raises(ToolPermissionError):
        sm.authorize("run_backtest")
    with pytest.raises(ToolPermissionError):
        sm.authorize("place_order")


def test_abort_path_from_quality_check():
    sm = HarnessStateMachine("a1")
    run_to(sm, State.CHECK_DATA_QUALITY)
    sm.abort("HARD_BLOCK: FUTURE_FUNDAMENTALS")
    assert allowed_next(State.ABORTED) == {State.LOG_AND_CLOSE}
    with pytest.raises(TransitionError):
        sm.advance(State.GENERATE_EXPLANATION)  # no explanation after a hard block
    sm.advance(State.LOG_AND_CLOSE)
    assert sm.finished and sm.abort_reason.startswith("HARD_BLOCK")


def test_non_enforcing_mode_records_violations():
    sm = HarnessStateMachine("a1", enforce=False)
    sm.advance(State.RUN_BACKTEST)
    assert not sm.authorize("get_stock_history")
    assert {v["kind"] for v in sm.violations} == {"invalid_transition", "tool_not_permitted"}


def test_log_and_close_cannot_bypass_mandatory_states():
    sm = HarnessStateMachine("a1", enforce=False)
    sm.advance(State.LOG_AND_CLOSE)
    kinds = [v["kind"] for v in sm.violations]
    assert "mandatory_state_skipped" in kinds


def test_terminal_state_has_no_exit():
    sm = HarnessStateMachine("a1")
    run_to(sm, State.LOG_AND_CLOSE)
    with pytest.raises(TransitionError):
        sm.advance(State.START)


def test_procedural_spec():
    spec = procedural_spec()
    assert spec["workflow"] == PDF_STATES
    assert spec["terminal_failure_state"] == "ABORTED"
    assert set(spec["mandatory"]) == {s.value for s in MANDATORY}
