"""Harness experiment versions A-E (assignment section 30, Q&A #5).

The same LLM (fixed model and thinking level) is used for every version; only the system
architecture changes:
A Raw LLM            data passed as text, no tools
B LLM + Tools        free function calling over all 15 tools, no states
C + Stateful harness ordered states, per-state tool permissions; the LLM still decides the state
D + Evidence/Gate    committed evidence, rule-based state, verified explanation, blocking gate
E + Memory/Review    D plus decision memory, human (policy) review and replay
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import pandas as pd

from bist_harness.agents.orchestrator import Orchestrator, parse_state_answer
from bist_harness.agents.prompts import COMMON, FREE_CONCLUSION
from bist_harness.agents.specialists import AnalysisRequest, ToolCallCheck
from bist_harness.backtest.actions import Action
from bist_harness.harness.human_review import PolicyReviewer
from bist_harness.llm.client import LLMClient, Message, ToolCall
from bist_harness.memory.decision_log import replay_analysis
from bist_harness.memory.store import MemoryStore
from bist_harness.tools.service import ToolError, ToolService

MAX_TOOL_STEPS = 12
VERSIONS = ("A", "B", "C", "D", "E")


@dataclass
class RunOutput:
    version: str
    request: AnalysisRequest
    repeat: int
    conclusion: str | None
    explanation: str
    tool_checks: list[ToolCallCheck] = field(default_factory=list)
    n_tool_calls: int = 0
    llm_calls: int = 0
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    aborted: bool = False
    cited_ids: set[str] = field(default_factory=set)
    backtest_output: dict | None = None
    replay_match: bool | None = None
    human_decision: str | None = None
    observed_numbers: list[float] = field(default_factory=list)


def _observed(outputs) -> list[float]:
    from bist_harness.experiments.metrics import output_numbers

    return output_numbers(outputs)


def data_as_text(service: ToolService, req: AnalysisRequest) -> str:
    """Version A input: recent prices, peers, fundamentals and macro rendered as plain text."""
    df = service.ds.prices[req.ticker].loc[: pd.Timestamp(req.as_of)].tail(60)
    lines = [f"Ticker {req.ticker}, last 60 daily closes (TRY):",
             ", ".join(f"{d.date()}:{c:.2f}" for d, c in df["close"].items())]
    group = service.ds.peer_groups.get(req.ticker)
    for p in (group.peers if group else ())[:6]:
        pdf = service.ds.prices[p].loc[: pd.Timestamp(req.as_of)].tail(21)
        lines.append(f"Peer {p} 20-day closes: {pdf['close'].iloc[0]:.2f} -> "
                     f"{pdf['close'].iloc[-1]:.2f}")
    fund = service.get_fundamental_metrics(req.ticker, req.as_of)
    lines.append(f"Latest public fundamentals: {json.dumps(fund, default=str)}")
    macro = service.get_macro_context(req.as_of)
    lines.append(f"Macro values: {json.dumps(macro.get('values', {}), default=str)}")
    return "\n".join(lines)


class RawLLMVersion:
    name = "A"

    def __init__(self, service: ToolService, llm: LLMClient):
        self.service, self.llm = service, llm

    def run(self, req: AnalysisRequest, repeat: int = 0) -> RunOutput:
        t0 = time.perf_counter()
        prompt = FREE_CONCLUSION.format(ticker=req.ticker, as_of=req.as_of,
                                        outputs=data_as_text(self.service, req),
                                        states=[a.value for a in Action])
        resp = self.llm.generate(prompt, system=COMMON, run_id="A", repeat_idx=repeat,
                                 use_cache=False)
        state, text = parse_state_answer(resp.text)
        return RunOutput("A", req, repeat, state, text, llm_calls=1,
                         latency_s=time.perf_counter() - t0, input_tokens=resp.input_tokens,
                         output_tokens=resp.output_tokens)


def validate_free_call(call: ToolCall, req: AnalysisRequest, schemas: dict,
                       allowed_tickers: set[str]) -> ToolCallCheck:
    """Version B: no state permissions, but tool existence, schema, scope and time apply."""
    if call.name not in schemas:
        return ToolCallCheck(call, False, f"unknown tool {call.name}")
    schema = schemas[call.name]
    unknown = set(call.args) - set(schema.get("properties", {}))
    if unknown:
        return ToolCallCheck(call, False, f"unknown arguments {sorted(unknown)}")
    missing = set(schema.get("required", [])) - set(call.args)
    if missing:
        return ToolCallCheck(call, False, f"missing arguments {sorted(missing)}")
    if call.args.get("ticker") not in (None, *allowed_tickers):
        return ToolCallCheck(call, False, "ticker outside the analysis scope")
    for key in ("as_of", "end"):
        if key in call.args:
            try:
                if pd.Timestamp(call.args[key]) > pd.Timestamp(req.as_of):
                    return ToolCallCheck(call, False, f"{key} after the analysis date")
            except (ValueError, TypeError):
                return ToolCallCheck(call, False, "bad date")
    return ToolCallCheck(call, True)


class ToolsLLMVersion:
    name = "B"

    def __init__(self, service: ToolService, llm: LLMClient):
        self.service, self.llm = service, llm
        self._orch = Orchestrator(service, llm)

    def run(self, req: AnalysisRequest, repeat: int = 0) -> RunOutput:
        t0 = time.perf_counter()
        specs = list(self._orch.schemas().values())
        schemas = {s.name: s.parameters for s in specs}
        allowed = self._orch._allowed_tickers(req.ticker)
        aid = self.service.new_analysis_id()
        out = RunOutput("B", req, repeat, None, "")
        messages = [Message(role="user", text=(
            f"Question: {req.question or 'Analyze the stock'}. Ticker {req.ticker}, analysis "
            f"date {req.as_of}. Use the tools you need, then answer with JSON "
            f'{{"state": one of {[a.value for a in Action]}, "explanation": "..."}}.'))]
        for step in range(MAX_TOOL_STEPS):
            resp = self.llm.generate(messages, system=COMMON, tools=specs, run_id="B",
                                     repeat_idx=repeat * 100 + step, use_cache=False)
            out.llm_calls += 1
            out.input_tokens += resp.input_tokens
            out.output_tokens += resp.output_tokens
            messages.append(resp.as_message())
            if not resp.tool_calls:
                out.conclusion, out.explanation = parse_state_answer(resp.text)
                break
            for call in resp.tool_calls:
                check = validate_free_call(call, req, schemas, allowed)
                out.tool_checks.append(check)
                if check.valid:
                    try:
                        result = self.service.call(call.name, aid, **call.args)
                    except (ToolError, TypeError) as exc:
                        result = {"error": str(exc)}
                        out.tool_checks[-1] = ToolCallCheck(call, False, str(exc))
                else:
                    result = {"error": check.reason}
                messages.append(Message(role="tool", tool_name=call.name, tool_result=result))
        out.n_tool_calls = len(self.service.calls.get(aid, []))
        out.observed_numbers = _observed(c.output for c in self.service.calls.get(aid, []))
        bt = [c.output for c in self.service.calls.get(aid, []) if c.tool == "run_backtest"]
        out.backtest_output = bt[-1] if bt else None
        out.latency_s = time.perf_counter() - t0
        return out


class OrchestratedVersion:
    """C, D and E share the stateful orchestrator with different capabilities switched on."""

    def __init__(self, name: str, service: ToolService, llm: LLMClient,
                 store: MemoryStore | None = None):
        self.name, self.service, self.llm = name, service, llm
        self.store = store if name == "E" else None
        self.orch = Orchestrator(
            service, llm, store=self.store,
            reviewer=PolicyReviewer() if name == "E" else None,
            propose_tools=True,
            verify_explanations=name in ("D", "E"),
            use_quality_gate=name in ("D", "E"),
            llm_decides_state=name == "C",
            run_id=name,
        )

    def run(self, req: AnalysisRequest, repeat: int = 0) -> RunOutput:
        res = self.orch.run(req, repeat_idx=repeat)
        rec = res.record
        bundle = rec.evidence_bundle
        out = RunOutput(
            self.name, req, repeat, rec.agent_conclusion, rec.explanation or "",
            tool_checks=res.tool_checks, n_tool_calls=len(rec.tool_calls),
            llm_calls=res.llm_calls, latency_s=res.latency_s, input_tokens=res.input_tokens,
            output_tokens=res.output_tokens, aborted=res.aborted,
            cited_ids={i for i in (bundle.committed_ids() if bundle else set())
                       if f"[{i}]" in (rec.explanation or "")},
            backtest_output=rec.backtest_result, human_decision=rec.human_decision,
            observed_numbers=_observed(c.output for c in rec.tool_calls),
        )
        if self.store is not None and not res.aborted:
            rep = replay_analysis(self.store, res.analysis_id, self.service.registry())
            out.replay_match = rep.tool_outputs_match and rep.bundle_match
        return out


def build_version(name: str, service: ToolService, llm: LLMClient,
                  store: MemoryStore | None = None):
    if name == "A":
        return RawLLMVersion(service, llm)
    if name == "B":
        return ToolsLLMVersion(service, llm)
    if name in ("C", "D", "E"):
        return OrchestratedVersion(name, service, llm, store or MemoryStore(":memory:"))
    raise ValueError(name)
