"""Financial Orchestrator: drives the stateful workflow end to end.

Per state: authorize and run the deterministic tool plan (plus validated LLM-proposed calls when
enabled), stop safely on a HARD_BLOCK, build evidence from tool outputs, verify the backtest,
let the LLM explain only the committed evidence (numbers verified, one retry, deterministic
fallback), obtain the human decision and log the full record for replay.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from bist_harness.agents.prompts import COMMON, EXPLANATION, FREE_CONCLUSION, RETRY
from bist_harness.agents.specialists import (
    STATE_OWNER,
    AnalysisRequest,
    ToolCallCheck,
    build_agents,
    default_plan,
    validate_tool_call,
)
from bist_harness.backtest.actions import Action
from bist_harness.evidence.citation import verify_explanation
from bist_harness.evidence.models import EvidenceBundle
from bist_harness.harness.states import TOOL_PERMISSIONS, WORKFLOW, HarnessStateMachine, State
from bist_harness.llm.client import LLMClient, Message, ToolCall, ToolSpec
from bist_harness.memory.decision_log import DecisionRecord, log_decision
from bist_harness.memory.store import MemoryStore
from bist_harness.quality.gate import GateStatus
from bist_harness.tools.service import ToolError, ToolService

DISCLAIMER = "Historical evidence only; no guarantee of future return."
Reviewer = Callable[[DecisionRecord], tuple[str, str, str | None]]


def tool_specs_from_server(service: ToolService) -> dict[str, ToolSpec]:
    """Tool schemas exactly as the MCP server publishes them."""
    from bist_harness.mcp_server.server import build_server

    tools = asyncio.run(build_server(service).list_tools())
    return {t.name: ToolSpec(t.name, t.description or "", t.input_schema) for t in tools}


def evidence_text(bundle: EvidenceBundle) -> str:
    return "\n".join(f"[{e.id}] {e.statement}" for e in bundle.committed)


def fallback_explanation(bundle: EvidenceBundle) -> str:
    """Deterministic template used when the LLM explanation cannot be verified."""
    lines = [f"Analytical state {bundle.proposed_state} for {bundle.ticker} as of "
             f"{bundle.as_of}."]
    lines += [f"[{e.id}] {e.statement}." for e in bundle.committed]
    if bundle.contradictions:
        lines.append("Contradictions: " + "; ".join(bundle.contradictions) + ".")
    lines.append(DISCLAIMER)
    return " ".join(lines)


def parse_state_answer(text: str) -> tuple[str | None, str]:
    """Parse {"state", "explanation"} JSON; unknown states map to None (unsupported)."""
    raw = text.strip().strip("`")
    try:
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except (ValueError, TypeError):
        return None, text
    try:
        state = Action(str(data.get("state", "")).strip().upper()).value
    except ValueError:
        state = None
    return state, str(data.get("explanation", ""))


@dataclass
class AnalysisResult:
    analysis_id: str
    record: DecisionRecord
    trace: list[str]
    violations: list[dict]
    tool_checks: list[ToolCallCheck] = field(default_factory=list)
    llm_calls: int = 0
    explanation_attempts: int = 0
    used_fallback: bool = False
    aborted: bool = False
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def invalid_tool_calls(self) -> int:
        return sum(not c.valid for c in self.tool_checks)


class Orchestrator:
    def __init__(
        self,
        service: ToolService,
        llm: LLMClient | None,
        store: MemoryStore | None = None,
        reviewer: Reviewer | None = None,
        propose_tools: bool = False,
        verify_explanations: bool = True,
        use_quality_gate: bool = True,
        llm_decides_state: bool = False,
        run_id: str = "harness",
    ):
        self.service = service
        self.llm = llm
        self.store = store
        self.reviewer = reviewer
        self.verify = verify_explanations
        self.use_gate = use_quality_gate
        self.llm_decides_state = llm_decides_state
        self.run_id = run_id
        self.agents = build_agents(llm, propose_tools)
        self.propose_tools = propose_tools
        self._schemas: dict[str, ToolSpec] | None = None

    # ----------------------------------------------------------------- helpers
    def schemas(self) -> dict[str, ToolSpec]:
        if self._schemas is None:
            self._schemas = tool_specs_from_server(self.service)
        return self._schemas

    def _allowed_tickers(self, ticker: str) -> set[str]:
        group = self.service.ds.peer_groups.get(ticker)
        return {ticker, *(group.peers if group else ())}

    def _execute(self, sm: HarnessStateMachine, aid: str, call: ToolCall, res: AnalysisResult
                 ) -> dict | None:
        if not sm.authorize(call.name):
            return None
        return self.service.call(call.name, aid, sm.state.value, **call.args)

    def _run_state(self, sm, aid, req, res, repeat_idx, variant=None) -> list[dict]:
        state = sm.state
        outputs = []
        executed: set[tuple] = set()
        owner = self.agents.get(STATE_OWNER.get(state, "orchestrator"))
        if self.propose_tools and owner is not None and TOOL_PERMISSIONS[state]:
            specs = [self.schemas()[n] for n in sorted(TOOL_PERMISSIONS[state])]
            proposals, tokens = owner.proposed_calls(state, req, specs, self.run_id,
                                                     repeat_idx)
            res.llm_calls += 1
            res.input_tokens += tokens
            schemas = {n: s.parameters for n, s in self.schemas().items()}
            for call in proposals:
                check = validate_tool_call(call, state, req, schemas,
                                           self._allowed_tickers(req.ticker))
                if check.valid:
                    try:
                        outputs.append((call, self._execute(sm, aid, call, res)))
                        executed.add((call.name, tuple(sorted(map(str, call.args.items())))))
                    except (ToolError, TypeError, ValueError) as exc:
                        # the tool rejected the arguments: an invalid call, not a crash
                        check = ToolCallCheck(call, False, f"tool rejected arguments: {exc}")
                res.tool_checks.append(check)
        for call in default_plan(state, req, aid, variant):
            key = (call.name, tuple(sorted(map(str, call.args.items()))))
            if key not in executed:
                outputs.append((call, self._execute(sm, aid, call, res)))
        return outputs

    def explain(self, bundle: EvidenceBundle, gate_status: str = "PASS", repeat_idx: int = 0
                ) -> str:
        """Verified explanation of an existing bundle (used by replay in regenerate mode)."""
        req = AnalysisRequest(ticker=bundle.ticker, as_of=bundle.as_of)
        res = AnalysisResult(bundle.analysis_id, DecisionRecord(ticker=bundle.ticker,
                                                                as_of=bundle.as_of), [], [])
        text, _ = self._explain(bundle, gate_status, req, res, repeat_idx)
        return text

    def _explain(self, bundle: EvidenceBundle, gate: str, req: AnalysisRequest,
                 res: AnalysisResult, repeat_idx: int) -> tuple[str, bool]:
        if self.llm is None:
            res.used_fallback = True
            return fallback_explanation(bundle), True
        prompt = EXPLANATION.format(
            state=bundle.proposed_state, ticker=bundle.ticker, as_of=bundle.as_of,
            evidence=evidence_text(bundle),
            contradictions="; ".join(bundle.contradictions) or "none",
            warnings="; ".join(bundle.warnings) or "none", gate=gate)
        messages = [Message(role="user", text=prompt)]
        numbers = bundle.committed_numbers()
        ids = bundle.committed_ids()
        for attempt in range(2):
            resp = self.llm.generate(messages, system=COMMON, run_id=self.run_id,
                                     repeat_idx=repeat_idx * 10 + attempt)
            res.llm_calls += 1
            res.explanation_attempts += 1
            res.input_tokens += resp.input_tokens
            res.output_tokens += resp.output_tokens
            text = resp.text.strip()
            if not self.verify:
                return text, verify_explanation(text, numbers, ids).valid
            check = verify_explanation(text, numbers, ids)
            if check.valid:
                return text, True
            messages += [resp.as_message(),
                         Message(role="user", text=RETRY.format(reasons="; ".join(
                             check.reasons)))]
        res.used_fallback = True
        return fallback_explanation(bundle), True

    def _free_conclusion(self, aid: str, req: AnalysisRequest, res: AnalysisResult,
                         repeat_idx: int) -> tuple[str | None, str]:
        """Version C: the LLM picks the state from raw tool outputs (no evidence rules)."""
        outputs = [{"tool": c.tool, "output": c.output}
                   for c in self.service.calls.get(aid, [])
                   if c.tool not in ("build_evidence_bundle", "check_data_quality")]
        prompt = FREE_CONCLUSION.format(
            ticker=req.ticker, as_of=req.as_of,
            outputs=json.dumps(outputs, default=str)[:12000],
            states=[a.value for a in Action])
        resp = self.llm.generate(prompt, system=COMMON, run_id=self.run_id,
                                 repeat_idx=repeat_idx)
        res.llm_calls += 1
        res.explanation_attempts += 1
        res.input_tokens += resp.input_tokens
        res.output_tokens += resp.output_tokens
        return parse_state_answer(resp.text)

    # ----------------------------------------------------------------- main loop
    def run(self, req: AnalysisRequest, repeat_idx: int = 0) -> AnalysisResult:
        t0 = time.perf_counter()
        aid = self.service.new_analysis_id()
        sm = HarnessStateMachine(aid)
        record = DecisionRecord(analysis_id=aid, ticker=req.ticker, as_of=req.as_of,
                                question=req.question, harness_version=self.run_id)
        res = AnalysisResult(aid, record, [], [])
        group = self.service.ds.peer_groups.get(req.ticker)
        record.sector = self.service.ds.universe.set_index("ticker").loc[req.ticker, "sector"]
        gate_status, gate_detail, bundle, variant = None, None, None, req.variant

        for state in WORKFLOW[1:]:
            if state is State.GENERATE_EXPLANATION:
                break
            sm.advance(state)
            if state is State.SELECT_UNIVERSE:
                record.layer_states["universe"] = {"ticker": req.ticker,
                                                   "peers": list(group.peers) if group else [],
                                                   "peer_tier": group.tier if group else None}
                continue
            if state is State.RUN_BACKTEST and variant is None:
                fund = [c.output for c in self.service.calls.get(aid, [])
                        if c.tool == "calculate_fundamental_change"]
                variant = "D" if fund and fund[-1].get("available") else "B"
            outputs = self._run_state(sm, aid, req, res, repeat_idx, variant)
            if state in (State.CHECK_DATA_QUALITY, State.RISK_GATE):
                gate = next(o for c, o in outputs if c.name == "check_data_quality")
                gate_detail = gate
                gate_status = gate["status"] if self.use_gate else None
                if gate_status == GateStatus.HARD_BLOCK:
                    sm.abort(f"HARD_BLOCK in {state}: "
                             + ", ".join(i["code"] for i in gate["hard_blocks"]))
                    res.aborted = True
                    break
                if state is State.RISK_GATE:
                    bundle_out = self._execute(sm, aid, ToolCall(
                        "build_evidence_bundle", {"analysis_id": aid, "ticker": req.ticker,
                                                  "as_of": req.as_of,
                                                  "gate_status": gate_status}), res)
                    bundle = EvidenceBundle(**bundle_out)
            if state is State.BUILD_EVIDENCE:
                bundle = EvidenceBundle(**outputs[-1][1])
            if state is State.RUN_BACKTEST:
                record.backtest_result = outputs[-1][1]
                record.strategy_variant = variant

        if not res.aborted:
            if not self.use_gate:  # without the gate, evidence is rebuilt after the backtest
                bundle = EvidenceBundle(**self.service.call(
                    "build_evidence_bundle", None, analysis_id=aid, ticker=req.ticker,
                    as_of=req.as_of))
            # GENERATE_EXPLANATION
            sm.advance(State.GENERATE_EXPLANATION)
            if self.llm_decides_state and self.llm is not None:
                state_answer, text = self._free_conclusion(aid, req, res, repeat_idx)
                record.agent_conclusion = state_answer
                record.explanation = text
                record.explanation_valid = verify_explanation(
                    text, bundle.committed_numbers(), bundle.committed_ids(),
                    require_citation=False).valid
            else:
                text, valid = self._explain(bundle, gate_status or "not run", req, res,
                                            repeat_idx)
                record.explanation, record.explanation_valid = text, valid
                record.agent_conclusion = bundle.proposed_state
            record.evidence_bundle = bundle
            # HUMAN_REVIEW
            sm.advance(State.HUMAN_REVIEW)
            record.tool_calls = list(self.service.calls.get(aid, []))
            if self.reviewer is not None:
                decision, reason, modified = self.reviewer(record)
                record.human_decision, record.human_reason = decision, reason
                record.human_modified_conclusion = modified
                record.reviewer = getattr(self.reviewer, "name", "reviewer")
        else:
            record.agent_conclusion = "ANALYSIS_UNSAFE"
            record.explanation = None
        sm.advance(State.LOG_AND_CLOSE)
        record.tool_calls = list(self.service.calls.get(aid, []))
        record.gate_status = gate_status
        record.gate_details = gate_detail
        record.workflow_trace = sm.trace()
        record.data_versions = {
            f"price:{req.ticker}": (self.service.ds.prices[req.ticker].attrs.get("metadata", {})
                                    .get("version") or "unknown")}
        record.llm_model = getattr(self.llm, "model", None)
        record.llm_thinking_level = getattr(self.llm, "thinking_level", None)
        record.layer_states.update(self._layer_states(aid))
        if self.store is not None:
            log_decision(self.store, record)
        res.trace, res.violations = sm.trace(), sm.violations
        res.latency_s = time.perf_counter() - t0
        return res

    def _layer_states(self, aid: str) -> dict:
        out = {}
        for c in self.service.calls.get(aid, []):
            if c.tool == "calculate_indicators":
                out["technical"] = {k: c.output.get(k) for k in
                                    ("rsi", "kama_state", "st_state", "cloud_position")}
            elif c.tool == "rank_sector_relative_strength":
                out["sector"] = {k: c.output.get(k) for k in
                                 ("lag_score", "peer_median_ret", "label", "peer_tier")}
            elif c.tool == "calculate_fundamental_change":
                out["fundamental"] = {k: c.output.get(k) for k in
                                      ("available", "fiscal_period", "revenue_growth_ytd")}
            elif c.tool == "get_macro_context":
                out["macro"] = c.output.get("regime")
        return out
