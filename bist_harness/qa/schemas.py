"""Data shapes of the question-answering layer.

The local model produces two things and nothing else:
1. a tool plan: JSON {"scenario": ..., "calls": [{"name": ..., "arguments": {...}}]}
2. an answer: Turkish text that cites evidence ids like [E1] and ends with the line
   "Analitik durum: <ACTION>", where ACTION is one of the allowed educational states.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from bist_harness.backtest.actions import Action

SCENARIOS = ("catch_up", "weekday_pattern", "technical_reversal", "fundamental_reaction",
             "macro_context", "general")
SCENARIOS_V2 = SCENARIOS[:-1] + ("period_stats", "condition_scan", "rule_backtest", "squeeze",
                                 "divergence", "general")
ACTION_LINE_RE = re.compile(r"Analitik durum\s*:\s*\**\s*([A-Z_]+)", re.IGNORECASE)
ALL_ACTIONS = tuple(a.value for a in Action)


class PlanParseError(ValueError):
    pass


@dataclass
class PlannedCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "arguments": self.arguments}


@dataclass
class ToolPlan:
    scenario: str
    calls: list[PlannedCall]

    def to_dict(self) -> dict:
        return {"scenario": self.scenario, "calls": [c.to_dict() for c in self.calls]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


def _first_json_object(text: str) -> dict:
    """The first balanced {...} object in the text (models sometimes add prose or fences)."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise PlanParseError("no JSON object found in the model output")


def parse_plan(text: str) -> ToolPlan:
    data = _first_json_object(text)
    calls = data.get("calls", data.get("tool_calls"))
    if not isinstance(calls, list):
        raise PlanParseError("plan has no 'calls' list")
    out = []
    for c in calls:
        if not isinstance(c, dict) or not isinstance(c.get("name"), str):
            raise PlanParseError(f"malformed call {c!r}")
        args = c.get("arguments", c.get("args", {}))
        if not isinstance(args, dict):
            raise PlanParseError(f"arguments of {c['name']} must be an object")
        out.append(PlannedCall(c["name"], args))
    scenario = data.get("scenario", "general")
    if scenario not in SCENARIOS_V2:
        scenario = "general"
    return ToolPlan(scenario, out)


def parse_action(answer: str) -> str | None:
    """The action named on the last 'Analitik durum:' line, if it is an allowed state."""
    found = ACTION_LINE_RE.findall(answer or "")
    if not found:
        return None
    value = found[-1].upper()
    return value if value in ALL_ACTIONS else None


def plan_json_schema(version: str = "qa-v1") -> dict:
    """JSON schema of a plan; qa-v2 allows the new scenario names."""
    schema = json.loads(json.dumps(PLAN_JSON_SCHEMA))
    if version != "qa-v1":
        schema["properties"]["scenario"]["enum"] = list(SCENARIOS_V2)
    return schema


PLAN_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "scenario": {"type": "string", "enum": list(SCENARIOS)},
        "calls": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
            "required": ["name", "arguments"]}},
    },
    "required": ["scenario", "calls"],
}
