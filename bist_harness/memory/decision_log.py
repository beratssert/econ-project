"""Decision log (assignment section 28) and replay (deterministic and regeneration)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from bist_harness.evidence.bundle import build_evidence_bundle
from bist_harness.evidence.models import EvidenceBundle, ToolCallRecord, stable_hash
from bist_harness.memory.store import MemoryStore

HumanDecision = Literal["ACCEPT", "MODIFY", "REJECT"]


class DecisionRecord(BaseModel):
    analysis_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(
        timespec="seconds"))
    harness_version: str = "E"
    question: str | None = None
    # ticker / timing / data
    ticker: str
    sector: str | None = None
    as_of: str
    market_data_period: tuple[str, str] | None = None
    data_versions: dict[str, str] = Field(default_factory=dict)
    publication_timestamps: dict[str, Any] = Field(default_factory=dict)
    # tools and states
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    workflow_trace: list[str] = Field(default_factory=list)
    layer_states: dict[str, Any] = Field(default_factory=dict)
    news_speech_sources: list[dict] = Field(default_factory=list)
    # evidence, strategy, gate
    evidence_bundle: EvidenceBundle | None = None
    strategy_variant: str | None = None
    backtest_result: dict[str, Any] | None = None
    gate_status: str | None = None
    gate_details: dict[str, Any] | None = None
    # conclusion
    agent_conclusion: str | None = None
    explanation: str | None = None
    explanation_valid: bool | None = None
    llm_model: str | None = None
    llm_thinking_level: str | None = None
    # human review
    human_decision: HumanDecision | None = None
    human_reason: str | None = None
    human_modified_conclusion: str | None = None
    reviewer: str | None = None
    reviewed_at: str | None = None
    disclaimer: str = ("Educational analytical state only; not investment advice and never "
                       "converted into an order.")


def log_decision(store: MemoryStore, record: DecisionRecord) -> str:
    for kind_key, version in record.data_versions.items():
        kind, _, key = kind_key.partition(":")
        store.record_version(kind or "data", key or kind_key, version)
    return store.save_decision(record.model_dump(mode="json"))


def record_human_review(store: MemoryStore, analysis_id: str, decision: HumanDecision,
                        reason: str, reviewer: str, modified_conclusion: str | None = None
                        ) -> None:
    if decision not in ("ACCEPT", "MODIFY", "REJECT"):
        raise ValueError("decision must be ACCEPT, MODIFY or REJECT")
    if not reason.strip():
        raise ValueError("a reason is required for every human review")
    if decision == "MODIFY" and not modified_conclusion:
        raise ValueError("MODIFY requires the modified conclusion")
    store.update_decision(analysis_id, human_decision=decision, human_reason=reason,
                          reviewer=reviewer, human_modified_conclusion=modified_conclusion,
                          reviewed_at=datetime.now(UTC).isoformat(timespec="seconds"))


@dataclass
class ReplayReport:
    analysis_id: str
    mode: str
    tool_outputs_match: bool
    mismatched_calls: list[str] = field(default_factory=list)
    bundle_match: bool = False
    conclusion_match: bool = False
    original_conclusion: str | None = None
    replayed_conclusion: str | None = None
    explanation: str | None = None


ToolRegistry = dict[str, Callable[..., dict]]
DERIVED_TOOLS = frozenset({"build_evidence_bundle", "check_data_quality"})


def replay_analysis(
    store: MemoryStore,
    analysis_id: str,
    tools: ToolRegistry,
    mode: Literal["deterministic", "regenerate"] = "deterministic",
    explain: Callable[[EvidenceBundle], str] | None = None,
    derived_tools: frozenset[str] = DERIVED_TOOLS,
) -> ReplayReport:
    """Re-run every logged tool call with the same arguments and compare.

    deterministic: tool outputs and the evidence bundle must match; the explanation is read
    from the log. regenerate: additionally calls `explain` (LLM) to produce a fresh explanation
    whose conclusion consistency can be measured.
    """
    rec = store.get_decision(analysis_id)
    if rec is None:
        raise KeyError(analysis_id)
    calls = [ToolCallRecord(**c) for c in rec["tool_calls"]]
    replayed, mismatched = [], []
    for c in calls:
        if c.tool in derived_tools:
            continue
        fn = tools.get(c.tool)
        if fn is None:
            mismatched.append(f"{c.call_id}:{c.tool}:missing")
            continue
        out = fn(**c.args)
        if stable_hash(out) != stable_hash(c.output):
            mismatched.append(f"{c.call_id}:{c.tool}")
        replayed.append(c.model_copy(update={"output": out}))
    original = rec.get("evidence_bundle")
    replayed = [c for c in replayed
                if not (c.tool == "run_backtest" and c.state == "PREVIEW_STRATEGIES")]
    bundle = build_evidence_bundle(analysis_id, rec["ticker"], rec["as_of"], replayed,
                                   gate_status=rec.get("gate_status"),
                                   warnings=(original or {}).get("warnings", []))
    bundle_match = original is not None and \
        EvidenceBundle(**original).fingerprint() == bundle.fingerprint()
    explanation = rec.get("explanation")
    if mode == "regenerate" and explain is not None:
        explanation = explain(bundle)
    return ReplayReport(
        analysis_id=analysis_id, mode=mode, tool_outputs_match=not mismatched,
        mismatched_calls=mismatched, bundle_match=bundle_match,
        conclusion_match=bundle.proposed_state == rec.get("agent_conclusion"),
        original_conclusion=rec.get("agent_conclusion"),
        replayed_conclusion=bundle.proposed_state, explanation=explanation,
    )
