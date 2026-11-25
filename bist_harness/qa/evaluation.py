"""Metrics for the local model (assignment section 30 and the grading announcement).

All metrics are computed from traces, so the same numbers can be re-derived from the delivered
trace files. They score the model's own outputs: the first plan and the first answer attempt
(before any retry or fallback), plus the final outcome of the harness.
"""

from __future__ import annotations

import statistics
from collections import Counter

KEY_ARGS = {
    "rank_sector_relative_strength": ("as_of", "window", "peers", "ticker"),
    "run_backtest": ("strategy", "variant", "start", "end", "peers", "horizons"),
    "test_weekday_pattern": ("ticker", "start", "end", "condition_days", "condition_sign",
                             "outcome_days", "outcome_sign", "oos_start", "oos_end", "weekday"),
    "detect_reversal_events": ("ticker", "event_type", "start", "end", "condition_sets"),
    "get_fundamental_metrics": ("ticker", "start", "end", "as_of"),
    "calculate_fundamental_change": ("ticker", "start", "end", "as_of"),
    "get_macro_context": ("start", "end", "ticker", "as_of"),
    "calculate_indicators": ("ticker", "as_of"),
    "check_data_quality": ("ticker",),
}
SCENARIO_TOOL = {"catch_up": "run_backtest", "weekday_pattern": "test_weekday_pattern",
                 "technical_reversal": "detect_reversal_events",
                 "fundamental_reaction": "calculate_fundamental_change",
                 "macro_context": "get_macro_context"}


def _norm(v):
    if isinstance(v, list):
        return tuple(sorted(_norm(x) for x in v)) if all(isinstance(x, str) for x in v) \
            else tuple(_norm(x) for x in v)
    return v


def call_matches(model_call: dict, ref_call: dict) -> bool:
    if model_call["name"] != ref_call["name"]:
        return False
    keys = KEY_ARGS.get(ref_call["name"], tuple(ref_call["arguments"]))
    ma, ra = model_call["arguments"], ref_call["arguments"]
    return all(_norm(ma.get(k)) == _norm(ra.get(k)) for k in keys if k in ra)


def plan_scores(model_calls: list[dict], ref_calls: list[dict]) -> dict:
    """Recall of reference calls (name + key arguments) and precision of the model's calls."""
    used, hits = set(), 0
    for r in ref_calls:
        for i, m in enumerate(model_calls):
            if i not in used and call_matches(m, r):
                used.add(i)
                hits += 1
                break
    names_ref = Counter(c["name"] for c in ref_calls)
    names_model = Counter(c["name"] for c in model_calls)
    name_hits = sum((names_ref & names_model).values())
    return {"call_recall": hits / len(ref_calls) if ref_calls else None,
            "call_precision": hits / len(model_calls) if model_calls else 0.0,
            "tool_name_recall": name_hits / sum(names_ref.values()) if ref_calls else None}


def first_plan_calls(trace: dict) -> list[dict]:
    from bist_harness.qa.schemas import PlanParseError, parse_plan

    first = next((c for c in trace["llm_calls"] if c["purpose"] == "plan_1"), None)
    if first is None:
        return []
    try:
        return [c.to_dict() for c in parse_plan(first["response"]).calls]
    except PlanParseError:
        return []


def trace_metrics(trace: dict, reference_plan: dict | None = None) -> dict:
    attempts = (trace.get("verification") or {}).get("attempts") or []
    first = attempts[0] if attempts else {}
    calls1 = first_plan_calls(trace)
    invalid1 = [i for i in trace.get("invalid_tool_calls", []) if i.get("attempt") == 1]
    executed_model = [c for c in trace["tool_calls"] if c["source"] == "model"]
    reasons = " ".join(str(i.get("reason")) for i in trace.get("invalid_tool_calls", []))
    scen = (reference_plan or {}).get("scenario") or trace.get("scenario")
    out = {
        "question": trace["question"], "scenario": scen,
        "plan_parsed": bool(calls1) or not invalid1,
        "n_planned_calls": len(calls1), "n_invalid_calls_first_plan": len(invalid1),
        "plan_attempts": trace.get("plan_attempts"),
        "numbers_checked": first.get("numbers_checked", 0),
        "unsupported_numbers": len(first.get("unsupported_numbers", [])),
        "answer_has_unsupported_number": bool(first.get("unsupported_numbers")),
        "first_answer_valid": bool(first.get("valid")),
        "first_answer_cites": bool(first.get("cited_ids")),
        "first_action": first.get("action"),
        "first_action_allowed": first.get("action") in (trace.get("allowed_states") or []),
        "advice_language": bool(first.get("advice_hits")),
        "final_source": trace["answer_source"], "final_state": trace["analytical_state"],
        "quality_check_skipped": any(v.get("kind") == "quality_check_skipped_by_model"
                                     for v in trace.get("harness_violations", [])),
        "required_tool_missing": scen in SCENARIO_TOOL and not any(
            c["name"] == SCENARIO_TOOL[scen] for c in executed_model),
        "date_after_cutoff_attempt": "after the analysis date" in reasons,
        "latency_s": sum(c.get("latency_s") or 0 for c in trace["llm_calls"]),
        "llm_calls": len(trace["llm_calls"]),
    }
    if reference_plan is not None:
        out.update(plan_scores(calls1, reference_plan["calls"]))
    return out


def aggregate(rows: list[dict]) -> dict:
    """Rates over questions (and numbers) for one model."""
    n = len(rows)
    if not n:
        return {}

    def rate(key):
        return round(sum(bool(r[key]) for r in rows) / n, 4)

    nums = sum(r["numbers_checked"] for r in rows)
    planned = sum(r["n_planned_calls"] for r in rows)
    out = {
        "n_runs": n,
        "numerical_hallucination_rate": round(sum(r["unsupported_numbers"] for r in rows)
                                              / nums, 4) if nums else None,
        "answers_with_invented_number": rate("answer_has_unsupported_number"),
        "invalid_tool_call_rate": round(sum(r["n_invalid_calls_first_plan"] for r in rows)
                                        / planned, 4) if planned else None,
        "unparseable_plan_rate": round(sum(not r["plan_parsed"] for r in rows) / n, 4),
        "unsupported_conclusion_rate": round(sum(
            not (r["first_answer_cites"] and r["first_action_allowed"]) for r in rows) / n, 4),
        "first_answer_valid_rate": rate("first_answer_valid"),
        "template_fallback_rate": round(sum(r["final_source"] != "model" for r in rows) / n, 4),
        "advice_language_rate": rate("advice_language"),
        "quality_check_skipped_rate": rate("quality_check_skipped"),
        "required_tool_missing_rate": rate("required_tool_missing"),
        "date_after_cutoff_attempt_rate": rate("date_after_cutoff_attempt"),
        "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 1),
    }
    with_ref = [r for r in rows if r.get("call_recall") is not None]
    if with_ref:
        out["tool_call_recall"] = round(statistics.mean(r["call_recall"] for r in with_ref), 4)
        out["tool_call_precision"] = round(statistics.mean(r["call_precision"]
                                                           for r in with_ref), 4)
        out["tool_name_recall"] = round(statistics.mean(r["tool_name_recall"]
                                                        for r in with_ref), 4)
    return out


def reproducibility(groups: dict[str, list[dict]]) -> dict:
    """Share of questions whose repeated runs gave the same plan, state and answer text."""
    same_plan = same_state = same_text = 0
    multi = {q: ts for q, ts in groups.items() if len(ts) > 1}
    for ts in multi.values():
        plans = {str(first_plan_calls(t)) for t in ts}
        same_plan += len(plans) == 1
        same_state += len({t["analytical_state"] for t in ts}) == 1
        same_text += len({t["final_answer"] for t in ts}) == 1
    n = len(multi)
    return {"n_questions_repeated": n,
            "same_plan_rate": round(same_plan / n, 4) if n else None,
            "same_state_rate": round(same_state / n, 4) if n else None,
            "same_answer_text_rate": round(same_text / n, 4) if n else None}
