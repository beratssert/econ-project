"""Full trace of one question-answer run (presentation announcement, item 1).

A trace holds everything needed to audit an answer: model and version, system and user prompts,
every tool call with its parameters, date range and output, the retrieved knowledge-base
documents, the final answer and how it was checked, timestamps, temperature and seed.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from bist_harness.qa.compact import compact
from bist_harness.qa.prompts import prompt_version
from bist_harness.settings import PROJECT_ROOT

TRACE_VERSION = "trace-v1"
REQUIRED = {
    "trace_version", "trace_id", "question", "scenario", "model", "generation",
    "system_prompts", "user_prompts", "llm_calls", "tool_calls", "evidence", "final_answer",
    "analytical_state", "answer_source", "verification", "timestamps", "analysis_date",
}
REQUIRED_MODEL = {"name", "base_model", "adapter_sha256", "backend"}
REQUIRED_TOOL = {"name", "arguments", "date_range", "state", "source", "status", "started_at",
                 "finished_at"}


def code_version() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_trace(run, model_info: dict, analysis_date: str, scenario_label: str | None = None
                ) -> dict:
    from bist_harness.rag.knowledge import KB_VERSION

    llm = run.llm_calls
    temps = sorted({c["temperature"] for c in llm if c["temperature"] is not None})
    seeds = sorted({c["seed"] for c in llm if c["seed"] is not None})
    return {
        "trace_version": TRACE_VERSION,
        "trace_id": run.analysis_id,
        "scenario": scenario_label or (run.plan.scenario if run.plan else None),
        "question": run.question,
        "analysis_date": analysis_date,
        "model": model_info,
        "generation": {"temperature": temps[0] if len(temps) == 1 else temps,
                       "seed": seeds[0] if len(seeds) == 1 else seeds,
                       "decoding": "greedy (temperature 0, top_k 1)", "response_cache": False},
        "versions": {"prompt": prompt_version(), "knowledge_base": KB_VERSION,
                     "code": code_version()},
        "system_prompts": [{"purpose": c["purpose"], "text": c["system_prompt"]} for c in llm],
        "user_prompts": [{"purpose": c["purpose"], "messages": c["messages"]} for c in llm],
        "llm_calls": llm,
        "retrieval": run.retrieval,
        "plan": run.plan.to_dict() if run.plan else None,
        "plan_attempts": run.plan_attempts,
        "invalid_tool_calls": run.invalid_calls,
        "tool_calls": run.tool_calls,
        "evidence": [{"id": e.id, "tool": e.tool, "source": e.source, "state": e.state,
                      "arguments": e.arguments, "shown_to_model": compact(e.output)}
                     for e in run.evidence],
        "workflow_states": run.workflow,
        "harness_violations": run.violations,
        "quality_gate": run.gate_status,
        "advice_request": run.advice_request,
        "certainty_claims": run.certainty_claims,
        "harness_notes": run.notes,
        "question_coverage": getattr(run, "coverage", []),
        "harness_added_calls": getattr(run, "augment", []),
        "allowed_states": run.allowed_actions,
        "final_answer": run.answer,
        "analytical_state": run.action,
        "answer_source": run.answer_source,
        "verification": run.verification,
        "human_review": run.human_review,
        "timestamps": {"started_at": run.started_at, "finished_at": run.finished_at},
    }


def validate_trace(trace: dict) -> list[str]:
    """Missing or malformed fields (empty list = valid)."""
    errors = [f"missing {k}" for k in sorted(REQUIRED - set(trace))]
    model = trace.get("model") or {}
    errors += [f"model.{k} missing" for k in sorted(REQUIRED_MODEL - set(model))]
    gen = trace.get("generation") or {}
    for k in ("temperature", "seed"):
        if gen.get(k) in (None, []):
            errors.append(f"generation.{k} missing")
    for i, c in enumerate(trace.get("tool_calls", [])):
        errors += [f"tool_calls[{i}].{k} missing" for k in sorted(REQUIRED_TOOL - set(c))]
        if c.get("status") == "ok" and "output" not in c:
            errors.append(f"tool_calls[{i}].output missing")
    if not trace.get("system_prompts") or not trace.get("user_prompts"):
        errors.append("prompts missing")
    ts = trace.get("timestamps") or {}
    if not ts.get("started_at") or not ts.get("finished_at"):
        errors.append("timestamps incomplete")
    if trace.get("answer_source") not in ("model", "template_fallback", "harness_abort"):
        errors.append("answer_source invalid")
    return errors


def write_trace(trace: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str) + "\n")
    return path
