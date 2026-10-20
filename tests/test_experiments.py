import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_tool_context

from bist_harness.agents.specialists import AnalysisRequest
from bist_harness.experiments.metrics import (
    backtest_correct,
    evidence_completeness,
    ground_truth,
    numerical_hallucination_rate,
    reproducibility,
    run_metrics,
    summarize,
    unsupported_conclusion,
)
from bist_harness.experiments.versions import (
    RunOutput,
    build_version,
    data_as_text,
    validate_free_call,
)
from bist_harness.llm import FakeLLM, LLMResponse, ToolCall
from bist_harness.tools.service import ToolService

AS_OF = "2026-10-16"
REQ = AnalysisRequest(ticker="AKBNK", as_of=AS_OF, question="catch-up?")


@pytest.fixture(scope="module")
def service():
    return ToolService(make_tool_context())


@pytest.fixture(scope="module")
def truth(service):
    return ground_truth(service, REQ)


def answer(state="WATCH", text="Sector lag observed; historical backtest checked."):
    return json.dumps({"state": state, "explanation": text})


def test_version_a_raw_llm(service):
    llm = FakeLLM([answer("POTENTIAL_CATCH_UP_CANDIDATE", "RSI is 12.3 and lag 45.6 pp.")])
    out = build_version("A", service, llm).run(REQ)
    assert out.conclusion == "POTENTIAL_CATCH_UP_CANDIDATE" and out.n_tool_calls == 0
    assert "AKBNK" in data_as_text(service, REQ)


def test_version_b_free_tool_loop(service):
    script = [
        LLMResponse("", [ToolCall("calculate_indicators", {"ticker": "AKBNK", "as_of": AS_OF}),
                         ToolCall("place_order", {"ticker": "AKBNK"}),
                         ToolCall("calculate_indicators", {"ticker": "AKBNK",
                                                           "as_of": "2030-01-01"})],
                    "fake", "low", 0.0),
        answer("HOLD"),
    ]
    out = build_version("B", service, FakeLLM(script)).run(REQ)
    assert out.conclusion == "HOLD" and out.n_tool_calls == 1
    assert sum(not c.valid for c in out.tool_checks) == 2


def test_version_c_llm_decides_state(service):
    def respond(messages):
        text = messages[-1].text or ""
        return "done" if "Current harness state" in text else answer("NOT_A_STATE")

    out = build_version("C", service, FakeLLM(respond)).run(REQ)
    assert out.conclusion is None  # invalid state -> unsupported
    assert out.n_tool_calls >= 15


def test_versions_d_and_e_rule_based(service, truth):
    def respond(messages):
        text = messages[-1].text or ""
        if "Current harness state" in text:
            return "done"
        return "Evidence reviewed [E1]. Historical evidence only; no guarantee of future return."

    d = build_version("D", service, FakeLLM(respond)).run(REQ)
    e = build_version("E", service, FakeLLM(respond)).run(REQ)
    assert d.conclusion == truth.state == e.conclusion
    assert e.human_decision in ("ACCEPT", "MODIFY", "REJECT") and e.replay_match is True
    assert d.cited_ids == {"E1"}


def test_validate_free_call():
    schemas = {"calculate_indicators": {"properties": {"ticker": {}, "as_of": {}},
                                        "required": ["ticker", "as_of"]}}
    assert validate_free_call(ToolCall("calculate_indicators", {"ticker": "AKBNK",
                                                                "as_of": AS_OF}),
                              REQ, schemas, {"AKBNK"}).valid
    assert not validate_free_call(ToolCall("x", {}), REQ, schemas, {"AKBNK"}).valid


def test_numerical_hallucination_rate():
    assert numerical_hallucination_rate("lag 8.5 pp and RSI 41.3", [8.5, 41.3]) == 0.0
    assert numerical_hallucination_rate("lag 8.5 pp and RSI 77.7", [8.5, 41.3]) == 0.5
    assert numerical_hallucination_rate("no numbers", []) == 0.0


def test_unsupported_conclusion():
    assert unsupported_conclusion(None, "HOLD")
    assert unsupported_conclusion("POTENTIAL_CATCH_UP_CANDIDATE", "WATCH")
    assert not unsupported_conclusion("POTENTIAL_CATCH_UP_CANDIDATE",
                                      "POTENTIAL_CATCH_UP_CANDIDATE")
    assert not unsupported_conclusion("WATCH", "HOLD")  # non-candidate states are cautious


def test_evidence_completeness_and_backtest(truth):
    out = RunOutput("A", REQ, 0, "HOLD", "RSI and peer lag; macro inflation; backtest 99.1%")
    assert evidence_completeness(out, truth) == pytest.approx(4 / 5)
    assert backtest_correct(out, truth) == 0.0
    same = RunOutput("D", REQ, 0, "HOLD", "", backtest_output=truth.backtest)
    assert backtest_correct(same, truth) == 1.0
    none = RunOutput("A", REQ, 0, "HOLD", "nothing")
    assert np.isnan(backtest_correct(none, truth))


def test_reproducibility_and_summary(truth):
    assert reproducibility(["A", "A", "B"]) == pytest.approx(2 / 3)
    rows = [run_metrics(RunOutput("A", REQ, r, c, "x"), truth)
            for r, c in enumerate(["HOLD", "HOLD", "WATCH"])]
    table = summarize(pd.DataFrame(rows))
    assert table.loc[0, "reproducibility"] == pytest.approx(2 / 3)
    assert table.loc[0, "runs"] == 3


def test_numbers_from_observed_tool_outputs_are_supported(truth):
    out = RunOutput("D", REQ, 0, "HOLD", "Variant A returned 77.77% [E1].",
                    observed_numbers=[77.77])
    assert run_metrics(out, truth)["numerical_hallucination_rate"] == 0.0
    blind = RunOutput("A", REQ, 0, "HOLD", "Variant A returned 77.77% [E1].")
    assert run_metrics(blind, truth)["numerical_hallucination_rate"] == 1.0
