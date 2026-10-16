"""Stateful harness (assignment section 23): ordered states and per-state tool permissions.

The 17 states of the assignment are used verbatim. One terminal state, ABORTED, is added: a
HARD_BLOCK from the data-quality or risk gate must stop the workflow safely, without generating
an explanation, and still be logged (sections 26 and 37, "safe failure states"). The only exit
from ABORTED is LOG_AND_CLOSE.

The LLM can neither invent actions nor skip mandatory states: every transition and every tool
call is checked here and violations are recorded (and raised when `enforce` is on).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class State(StrEnum):
    START = "START"
    SELECT_UNIVERSE = "SELECT_UNIVERSE"
    LOAD_MARKET_DATA = "LOAD_MARKET_DATA"
    CHECK_DATA_QUALITY = "CHECK_DATA_QUALITY"
    CALCULATE_TECHNICALS = "CALCULATE_TECHNICALS"
    RUN_SECTOR_RELATIVE_ANALYSIS = "RUN_SECTOR_RELATIVE_ANALYSIS"
    RUN_PATTERN_AND_REVERSAL_ANALYSIS = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    LOAD_FUNDAMENTALS = "LOAD_FUNDAMENTALS"
    LOAD_MACRO_CONTEXT = "LOAD_MACRO_CONTEXT"
    LOAD_NEWS_AND_SPEECH_CONTEXT = "LOAD_NEWS_AND_SPEECH_CONTEXT"
    BUILD_EVIDENCE = "BUILD_EVIDENCE"
    PREVIEW_STRATEGIES = "PREVIEW_STRATEGIES"
    RUN_BACKTEST = "RUN_BACKTEST"
    RISK_GATE = "RISK_GATE"
    GENERATE_EXPLANATION = "GENERATE_EXPLANATION"
    HUMAN_REVIEW = "HUMAN_REVIEW"
    LOG_AND_CLOSE = "LOG_AND_CLOSE"
    ABORTED = "ABORTED"


WORKFLOW: tuple[State, ...] = tuple(s for s in State if s is not State.ABORTED)
assert len(WORKFLOW) == 17

TOOL_PERMISSIONS: dict[State, frozenset[str]] = {
    State.START: frozenset(),
    State.SELECT_UNIVERSE: frozenset(),
    State.LOAD_MARKET_DATA: frozenset({"get_stock_history", "get_index_history"}),
    State.CHECK_DATA_QUALITY: frozenset({"check_data_quality"}),
    State.CALCULATE_TECHNICALS: frozenset({"calculate_indicators", "find_support_resistance"}),
    State.RUN_SECTOR_RELATIVE_ANALYSIS: frozenset({"rank_sector_relative_strength"}),
    State.RUN_PATTERN_AND_REVERSAL_ANALYSIS: frozenset({"detect_reversal_events",
                                                       "test_weekday_pattern"}),
    State.LOAD_FUNDAMENTALS: frozenset({"get_fundamental_metrics",
                                        "calculate_fundamental_change"}),
    State.LOAD_MACRO_CONTEXT: frozenset({"get_macro_context"}),
    State.LOAD_NEWS_AND_SPEECH_CONTEXT: frozenset({"get_news_events", "get_speech_features"}),
    State.BUILD_EVIDENCE: frozenset({"build_evidence_bundle"}),
    State.PREVIEW_STRATEGIES: frozenset({"run_backtest"}),
    State.RUN_BACKTEST: frozenset({"run_backtest"}),
    State.RISK_GATE: frozenset({"check_data_quality", "build_evidence_bundle"}),
    State.GENERATE_EXPLANATION: frozenset(),
    State.HUMAN_REVIEW: frozenset(),
    State.LOG_AND_CLOSE: frozenset(),
    State.ABORTED: frozenset(),
}

MANDATORY = (State.CHECK_DATA_QUALITY, State.BUILD_EVIDENCE, State.RUN_BACKTEST,
             State.RISK_GATE, State.HUMAN_REVIEW)


class HarnessViolation(RuntimeError):
    pass


class ToolPermissionError(HarnessViolation):
    pass


class TransitionError(HarnessViolation):
    pass


def allowed_next(state: State) -> set[State]:
    if state is State.LOG_AND_CLOSE:
        return set()
    if state is State.ABORTED:
        return {State.LOG_AND_CLOSE}
    nxt = {WORKFLOW[WORKFLOW.index(state) + 1], State.ABORTED}
    return nxt


@dataclass
class HarnessStateMachine:
    analysis_id: str
    enforce: bool = True
    state: State = State.START
    history: list[State] = field(default_factory=lambda: [State.START])
    violations: list[dict] = field(default_factory=list)
    abort_reason: str | None = None

    def _violate(self, kind: str, detail: str, exc: type[HarnessViolation]) -> None:
        self.violations.append({"state": self.state.value, "kind": kind, "detail": detail})
        if self.enforce:
            raise exc(f"{kind}: {detail}")

    def advance(self, to: State | str) -> State:
        target = State(to)
        if target not in allowed_next(self.state):
            self._violate("invalid_transition", f"{self.state} -> {target}", TransitionError)
            if self.enforce:
                return self.state
        if target is State.LOG_AND_CLOSE and self.state is not State.ABORTED:
            missing = [s for s in MANDATORY if s not in self.history]
            if missing:
                self._violate("mandatory_state_skipped", ", ".join(missing), TransitionError)
        self.state = target
        self.history.append(target)
        return target

    def abort(self, reason: str) -> State:
        self.abort_reason = reason
        return self.advance(State.ABORTED)

    def authorize(self, tool: str) -> bool:
        """True if `tool` may be called in the current state; records a violation otherwise."""
        if tool in TOOL_PERMISSIONS[self.state]:
            return True
        self._violate("tool_not_permitted", f"{tool} in {self.state}", ToolPermissionError)
        return False

    @property
    def finished(self) -> bool:
        return self.state is State.LOG_AND_CLOSE

    def trace(self) -> list[str]:
        return [s.value for s in self.history]


def procedural_spec() -> dict:
    """Workflow order and permissions, stored in procedural memory."""
    return {
        "workflow": [s.value for s in WORKFLOW],
        "terminal_failure_state": State.ABORTED.value,
        "mandatory": [s.value for s in MANDATORY],
        "tool_permissions": {s.value: sorted(t) for s, t in TOOL_PERMISSIONS.items()},
    }
