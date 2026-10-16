"""Evidence data model: tool calls, observed context and the committed evidence set."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Layer = Literal["technical", "sector", "pattern", "fundamental", "macro", "news", "speech",
                "backtest", "quality"]


def stable_hash(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


class ToolCallRecord(BaseModel):
    call_id: str
    tool: str
    args: dict[str, Any]
    output: dict[str, Any]
    state: str | None = None
    started_at: datetime | None = None
    duration_s: float | None = None

    @property
    def output_hash(self) -> str:
        return stable_hash(self.output)


class ObservedFeature(BaseModel):
    name: str
    value: Any
    layer: Layer
    source_call_id: str


class EvidenceItem(BaseModel):
    id: str  # E1, E2, ...
    statement: str
    layer: Layer
    values: dict[str, float] = Field(default_factory=dict)
    source_call_id: str
    source_tool: str
    polarity: Literal["supporting", "contradicting", "neutral"] = "neutral"
    tags: list[str] = Field(default_factory=list)


class EvidenceBundle(BaseModel):
    analysis_id: str
    ticker: str
    as_of: str
    observed: list[ObservedFeature]
    committed: list[EvidenceItem]
    warnings: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    proposed_state: str | None = None
    state_reasons: list[str] = Field(default_factory=list)

    def committed_ids(self) -> set[str]:
        return {e.id for e in self.committed}

    def committed_numbers(self) -> list[float]:
        return [v for e in self.committed for v in e.values.values()]

    def by_tag(self, tag: str) -> list[EvidenceItem]:
        return [e for e in self.committed if tag in e.tags]

    def fingerprint(self) -> str:
        return stable_hash(self.model_dump(mode="json"))
