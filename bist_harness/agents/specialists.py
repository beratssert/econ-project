"""Specialist agents: a role, the states they own, a deterministic tool plan and (optionally)
LLM-proposed tool calls that the harness validates before execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd

from bist_harness.agents.prompts import AGENT_ROLES, COMMON, TOOL_SELECTION
from bist_harness.harness.states import TOOL_PERMISSIONS, State
from bist_harness.llm.client import LLMClient, ToolCall, ToolSpec

STATE_GOALS = {
    State.LOAD_MARKET_DATA: "load the stock and XU100 price history",
    State.CHECK_DATA_QUALITY: "check data quality before any analysis",
    State.CALCULATE_TECHNICALS: "compute the technical indicator state",
    State.RUN_SECTOR_RELATIVE_ANALYSIS: "measure the stock against its leave-one-out peers",
    State.RUN_PATTERN_AND_REVERSAL_ANALYSIS: "get historical reversal and calendar statistics",
    State.LOAD_FUNDAMENTALS: "load point-in-time fundamentals and their changes",
    State.LOAD_MACRO_CONTEXT: "load the macro context known at the analysis date",
    State.LOAD_NEWS_AND_SPEECH_CONTEXT: "load timestamped news and verified speech claims",
    State.PREVIEW_STRATEGIES: "preview strategy variants A-D on the common window",
    State.RUN_BACKTEST: "backtest the selected strategy variant",
}

STATE_OWNER = {
    State.LOAD_MARKET_DATA: "market",
    State.CHECK_DATA_QUALITY: "risk",
    State.CALCULATE_TECHNICALS: "market",
    State.RUN_SECTOR_RELATIVE_ANALYSIS: "market",
    State.RUN_PATTERN_AND_REVERSAL_ANALYSIS: "market",
    State.LOAD_FUNDAMENTALS: "fundamental_macro",
    State.LOAD_MACRO_CONTEXT: "fundamental_macro",
    State.LOAD_NEWS_AND_SPEECH_CONTEXT: "news_speech",
    State.BUILD_EVIDENCE: "orchestrator",
    State.PREVIEW_STRATEGIES: "strategy",
    State.RUN_BACKTEST: "strategy",
    State.RISK_GATE: "risk",
    State.GENERATE_EXPLANATION: "orchestrator",
}

COMMON_WINDOW_START = "2025-01-02"
REVERSAL_EVENTS = ("bb_lower_touch", "st_flip_bullish")


@dataclass
class AnalysisRequest:
    ticker: str
    as_of: str
    question: str = ""
    lookback_days: int = 730
    variant: str | None = None  # chosen in RUN_BACKTEST when None


def default_plan(state: State, req: AnalysisRequest, analysis_id: str,
                 variant: str | None = None) -> list[ToolCall]:
    """Mandatory deterministic tool calls for each state."""
    start = (pd.Timestamp(req.as_of) - timedelta(days=req.lookback_days)).date().isoformat()
    t, a = req.ticker, req.as_of
    plans = {
        State.LOAD_MARKET_DATA: [
            ToolCall("get_stock_history", {"ticker": t, "start": start, "end": a}),
            ToolCall("get_index_history", {"index": "XU100", "start": start, "end": a})],
        State.CHECK_DATA_QUALITY: [
            ToolCall("check_data_quality", {"ticker": t, "as_of": a,
                                            "analysis_id": analysis_id})],
        State.CALCULATE_TECHNICALS: [
            ToolCall("calculate_indicators", {"ticker": t, "as_of": a}),
            ToolCall("find_support_resistance", {"ticker": t, "as_of": a})],
        State.RUN_SECTOR_RELATIVE_ANALYSIS: [
            ToolCall("rank_sector_relative_strength", {"ticker": t, "as_of": a, "window": 20})],
        State.RUN_PATTERN_AND_REVERSAL_ANALYSIS: [
            ToolCall("detect_reversal_events", {"ticker": t, "event_type": e, "as_of": a,
                                                "horizon": 5}) for e in REVERSAL_EVENTS],
        State.LOAD_FUNDAMENTALS: [
            ToolCall("get_fundamental_metrics", {"ticker": t, "as_of": a}),
            ToolCall("calculate_fundamental_change", {"ticker": t, "as_of": a})],
        State.LOAD_MACRO_CONTEXT: [ToolCall("get_macro_context", {"as_of": a})],
        State.LOAD_NEWS_AND_SPEECH_CONTEXT: [
            ToolCall("get_news_events", {"as_of": a, "ticker": t}),
            ToolCall("get_speech_features", {"as_of": a})],
        State.BUILD_EVIDENCE: [
            ToolCall("build_evidence_bundle", {"analysis_id": analysis_id, "ticker": t,
                                               "as_of": a})],
        State.PREVIEW_STRATEGIES: [
            ToolCall("run_backtest", {"variant": v, "start": COMMON_WINDOW_START, "end": a})
            for v in "ABCD"],
        State.RUN_BACKTEST: [
            ToolCall("run_backtest", {"variant": variant or "B", "start": COMMON_WINDOW_START,
                                      "end": a})],
        State.RISK_GATE: [
            ToolCall("check_data_quality", {"ticker": t, "as_of": a, "analysis_id": analysis_id,
                                            "requires_fundamentals": variant in ("C", "D")})],
    }
    return plans.get(state, [])


@dataclass
class ToolCallCheck:
    call: ToolCall
    valid: bool
    reason: str | None = None


def validate_tool_call(call: ToolCall, state: State, req: AnalysisRequest,
                       schemas: dict[str, dict], allowed_tickers: set[str]) -> ToolCallCheck:
    """Reject calls that are not permitted, malformed, about other tickers or the future."""
    if call.name not in TOOL_PERMISSIONS[state]:
        return ToolCallCheck(call, False, f"{call.name} not permitted in {state}")
    schema = schemas.get(call.name, {})
    props = set(schema.get("properties", {}))
    unknown = set(call.args) - props
    if unknown:
        return ToolCallCheck(call, False, f"unknown arguments {sorted(unknown)}")
    missing = set(schema.get("required", [])) - set(call.args)
    if missing:
        return ToolCallCheck(call, False, f"missing arguments {sorted(missing)}")
    ticker = call.args.get("ticker")
    if ticker is not None and ticker not in allowed_tickers:
        return ToolCallCheck(call, False, f"ticker {ticker} outside the analysis scope")
    for key in ("as_of", "end"):
        if key in call.args:
            try:
                if pd.Timestamp(call.args[key]) > pd.Timestamp(req.as_of):
                    return ToolCallCheck(call, False, f"{key} after the analysis date")
            except (ValueError, TypeError):
                return ToolCallCheck(call, False, f"bad date {call.args[key]!r}")
    return ToolCallCheck(call, True)


@dataclass
class SpecialistAgent:
    key: str
    llm: LLMClient | None = None
    propose_tools: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def role(self) -> str:
        return AGENT_ROLES[self.key]

    def proposed_calls(self, state: State, req: AnalysisRequest, tool_specs: list[ToolSpec],
                       run_id: str, repeat_idx: int) -> tuple[list[ToolCall], int]:
        """LLM-proposed calls for this state and the tokens the proposal cost."""
        if not (self.propose_tools and self.llm and tool_specs):
            return [], 0
        prompt = TOOL_SELECTION.format(state=state.value, goal=STATE_GOALS.get(state, ""),
                                       ticker=req.ticker, as_of=req.as_of)
        resp = self.llm.generate(prompt, system=f"{COMMON}\n{self.role}", tools=tool_specs,
                                 run_id=run_id, repeat_idx=repeat_idx)
        return list(resp.tool_calls), resp.input_tokens + resp.output_tokens


def build_agents(llm: LLMClient | None, propose_tools: bool) -> dict[str, SpecialistAgent]:
    return {k: SpecialistAgent(k, llm, propose_tools) for k in AGENT_ROLES}
