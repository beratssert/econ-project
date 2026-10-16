import json

import pandas as pd
from conftest import make_tool_context

from bist_harness.agents.specialists import AnalysisRequest
from bist_harness.experiments.run_experiments import (
    load_questions,
    run_experiments,
    write_report,
)
from bist_harness.llm import FakeLLM
from bist_harness.tools.service import ToolService


def scripted_llm():
    def respond(messages):
        text = messages[-1].text or ""
        if "Current harness state" in text:
            return "done"
        if "Return only JSON" in text:
            return json.dumps({"state": "WATCH", "explanation": "Peer lag 12.34 pp."})
        return "Evidence reviewed [E1]. Historical evidence only; no guarantee of future return."
    return FakeLLM(respond)


def test_question_set_is_fixed():
    reqs = load_questions()
    assert len(reqs) == 10
    assert all(r.question for r in reqs)
    assert all(pd.Timestamp(r.as_of) >= pd.Timestamp("2025-01-01") for r in reqs)


def test_run_and_report(tmp_path):
    service = ToolService(make_tool_context())
    reqs = [AnalysisRequest("AKBNK", "2026-10-16", "q"), AnalysisRequest("THYAO", "2026-09-15",
                                                                          "q")]
    runs = run_experiments(service, scripted_llm(), reqs, "ACDE", repeats=2, log=lambda m: None)
    assert len(runs) == 2 * 4 * 2
    summary = write_report(runs, tmp_path, {"model": "fake", "thinking_level": "low",
                                            "repeats": 2, "questions": 2})
    assert set(summary["version"]) == set("ACDE")
    assert (tmp_path / "runs.csv").exists() and (tmp_path / "summary.md").exists()
    s = summary.set_index("version")
    assert s.loc["A", "numerical_hallucination_rate"] > 0  # 12.34 is not in any tool output
    assert s.loc["D", "numerical_hallucination_rate"] == 0
    assert s.loc["E", "reproducibility"] == 1.0
    assert "Halit Dündar" in (tmp_path / "summary.md").read_text()


def test_crashing_version_is_recorded(tmp_path):
    service = ToolService(make_tool_context())
    runs = run_experiments(service, FakeLLM([]), [AnalysisRequest("AKBNK", "2026-10-16", "q")],
                           "A", repeats=1, log=lambda m: None)
    assert "error" in runs.columns and runs.loc[0, "unsupported_conclusion"]
