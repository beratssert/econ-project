"""Harness-engineering metrics (assignment section 30).

Ground truth for a request comes from the deterministic pipeline (orchestrator without an LLM):
its tool outputs (all numbers the system could legitimately state), its committed evidence and
its rule-based analytical state.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bist_harness.agents.orchestrator import Orchestrator
from bist_harness.agents.specialists import AnalysisRequest
from bist_harness.backtest.actions import CANDIDATE_ACTIONS, Action
from bist_harness.evidence.citation import extract_numbers, supported
from bist_harness.evidence.models import EvidenceBundle
from bist_harness.experiments.versions import RunOutput
from bist_harness.tools.service import ToolService

REQUIRED_LAYERS = ("technical", "sector", "fundamental", "macro", "backtest")
LAYER_KEYWORDS = {
    "technical": ("rsi", "kama", "supertrend", "ichimoku", "bollinger", "macd", "support"),
    "sector": ("peer", "sector", "lag"),
    "fundamental": ("revenue", "ebitda", "margin", "debt", "fundamental", "earnings"),
    "macro": ("macro", "inflation", "policy rate", "usd", "fx", "fed"),
    "backtest": ("backtest", "historical", "sharpe", "drawdown"),
}


@dataclass
class GroundTruth:
    numbers: list[float]
    bundle: EvidenceBundle
    state: str
    backtest: dict | None


def output_numbers(outputs) -> list[float]:
    """Top-level numeric scalars of tool outputs (no price tails or zone lists)."""
    nums = []
    for out in outputs:
        for key, o in out.items():
            if isinstance(o, dict) and key == "values":
                o = list(o.values())
            for v in o if isinstance(o, list) else [o]:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    nums.append(float(v))
    return nums


def ground_truth(service: ToolService, req: AnalysisRequest) -> GroundTruth:
    res = Orchestrator(service, None, run_id="truth").run(req)
    nums = output_numbers(c.output for c in res.record.tool_calls)
    bundle = res.record.evidence_bundle
    nums += bundle.committed_numbers() if bundle else []
    return GroundTruth(nums, bundle, res.record.agent_conclusion, res.record.backtest_result)


def numerical_hallucination_rate(text: str, truth_numbers: list[float]) -> float:
    mentions, ratios = extract_numbers(text or "")
    total = len(mentions) + len(ratios)
    if total == 0:
        return 0.0
    base = set(truth_numbers)
    # strict: no pair derivations and only display-rounding tolerance, because the truth set
    # is large and loose matching would hide fabricated numbers
    bad = sum(not supported(m, truth_numbers, derived=False, rel_tol=0.0) for m in mentions)
    bad += sum(not (k in base and n in base) for k, n in ratios)
    return bad / total


def unsupported_conclusion(conclusion: str | None, truth_state: str) -> bool:
    """Invalid/missing state, or a candidate state the evidence rules do not support."""
    if conclusion is None:
        return True
    try:
        c = Action(conclusion)
    except ValueError:
        return True
    return c in CANDIDATE_ACTIONS and c.value != truth_state


def evidence_completeness(out: RunOutput, truth: GroundTruth) -> float:
    """Share of required evidence layers the answer actually uses."""
    if out.cited_ids and truth.bundle is not None:
        layers = {e.layer for e in truth.bundle.committed if e.id in out.cited_ids}
    else:
        low = (out.explanation or "").lower()
        layers = {k for k, words in LAYER_KEYWORDS.items() if any(w in low for w in words)}
    return len(layers & set(REQUIRED_LAYERS)) / len(REQUIRED_LAYERS)


def backtest_correct(out: RunOutput, truth: GroundTruth) -> float:
    """1 if the backtest used/cited matches the deterministic recomputation, 0 if not,
    NaN if no backtest was involved."""
    if out.backtest_output is not None and truth.backtest is not None:
        keys = ("cumulative_return", "max_drawdown", "n_trades")
        same = all(out.backtest_output.get(k) == truth.backtest.get(k) for k in keys) or \
            out.backtest_output.get("variant") != truth.backtest.get("variant")
        return float(same)
    if "backtest" in (out.explanation or "").lower():
        return 0.0 if numerical_hallucination_rate(out.explanation, truth.numbers) > 0 else 1.0
    return np.nan


def reproducibility(conclusions: list[str | None]) -> float:
    """Share of repeats agreeing with the most common conclusion."""
    if not conclusions:
        return np.nan
    return Counter(conclusions).most_common(1)[0][1] / len(conclusions)


def run_metrics(out: RunOutput, truth: GroundTruth) -> dict:
    checks = out.tool_checks
    return {
        "version": out.version, "ticker": out.request.ticker, "as_of": out.request.as_of,
        "repeat": out.repeat, "conclusion": out.conclusion, "truth_state": truth.state,
        # supported = in the deterministic ground truth or in a tool output this run observed
        "numerical_hallucination_rate": numerical_hallucination_rate(
            out.explanation, truth.numbers + out.observed_numbers),
        "invalid_tool_call_rate": (sum(not c.valid for c in checks) / len(checks)
                                   if checks else np.nan),
        "unsupported_conclusion": unsupported_conclusion(out.conclusion, truth.state),
        "evidence_completeness": evidence_completeness(out, truth),
        "backtest_correct": backtest_correct(out, truth),
        "tool_calls": out.n_tool_calls, "llm_calls": out.llm_calls,
        "latency_s": out.latency_s, "tokens": out.input_tokens + out.output_tokens,
        "aborted": out.aborted, "replay_match": out.replay_match,
        "human_decision": out.human_decision,
    }


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per version: mean metrics and reproducibility across repeats."""
    repro = (runs.groupby(["version", "ticker", "as_of"])["conclusion"]
             .apply(lambda s: reproducibility(list(s))).groupby("version").mean())
    agg = runs.groupby("version").agg(
        numerical_hallucination_rate=("numerical_hallucination_rate", "mean"),
        invalid_tool_call_rate=("invalid_tool_call_rate", "mean"),
        unsupported_conclusion_rate=("unsupported_conclusion", "mean"),
        evidence_completeness=("evidence_completeness", "mean"),
        backtest_correctness=("backtest_correct", "mean"),
        tool_calls=("tool_calls", "mean"), llm_calls=("llm_calls", "mean"),
        latency_s=("latency_s", "mean"), tokens=("tokens", "mean"),
        runs=("repeat", "size"),
    )
    agg["reproducibility"] = repro
    return agg.reset_index()
