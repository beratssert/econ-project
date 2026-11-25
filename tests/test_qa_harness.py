import json

import pytest
from conftest import make_tool_context

from bist_harness.cutoff import cut_context
from bist_harness.harness.states import WORKFLOW
from bist_harness.llm.client import FakeLLM
from bist_harness.qa.harness import QAHarness
from bist_harness.tools.service import ToolService

CUT = "2026-09-10"


def plan(*calls, scenario="catch_up"):
    return json.dumps({"scenario": scenario,
                       "calls": [{"name": n, "arguments": a} for n, a in calls]})


@pytest.fixture()
def svc():
    return ToolService(cut_context(make_tool_context(), CUT))


GOOD = plan(("rank_sector_relative_strength",
             {"as_of": CUT, "peers": ["AKBNK", "GARAN", "ISCTR"], "window": 20}),
            ("check_data_quality", {"ticker": "AKBNK", "as_of": CUT}),
            ("run_backtest", {"strategy": "catch_up", "peers": ["AKBNK", "GARAN", "ISCTR"],
                              "start": "2025-01-01", "end": CUT}))


def test_valid_plan_runs_through_all_states(svc):
    h = QAHarness(svc, FakeLLM([GOOD]), CUT)
    run = h.plan_and_execute("Bankalarda geride kalan hangisi?")
    assert run.plan_attempts == 1 and not run.invalid_calls
    assert run.workflow == [s.value for s in WORKFLOW[:14]]
    tools = [(c["name"], c["source"], c["state"]) for c in run.tool_calls]
    assert ("rank_sector_relative_strength", "model", "RUN_SECTOR_RELATIVE_ANALYSIS") in tools
    assert ("run_backtest", "model", "RUN_BACKTEST") in tools
    # model checked AKBNK; the harness adds GARAN and ISCTR and records the skip
    added = [c for c in run.tool_calls if c["source"] == "harness"
             and c["state"] == "CHECK_DATA_QUALITY"]
    assert {c["arguments"]["ticker"] for c in added} == {"GARAN", "ISCTR"}
    assert {v["detail"] for v in run.violations} == {"GARAN", "ISCTR"}
    assert run.gate_status in ("PASS", "PASS_WITH_WARNINGS")
    assert [e.id for e in run.evidence] == [f"E{i}" for i in range(1, len(run.evidence) + 1)]
    llm = run.llm_calls[0]
    assert llm["purpose"] == "plan_1" and "2026-09-10" in llm["system_prompt"]
    assert run.tool_calls[0]["date_range"]


def test_invalid_plan_gets_one_retry_then_valid_calls_only(svc):
    bad = plan(("rank_sector_relative_strength", {"as_of": "2026-10-01",
                                                  "peers": ["AKBNK", "GARAN"]}),
               ("get_stock_history", {"ticker": "NOPE", "start": "2025-01-01", "end": CUT}),
               ("delete_everything", {}),
               ("calculate_indicators", {"ticker": "AKBNK", "as_of": CUT, "foo": 1}))
    llm = FakeLLM([bad, "still not json"])
    run = QAHarness(svc, llm, CUT).plan_and_execute("soru")
    assert run.plan_attempts == 2
    reasons = " ".join(i["reason"] for i in run.invalid_calls)
    for frag in ("after the analysis date", "unknown tickers", "not plannable",
                 "unknown arguments", "no JSON"):
        assert frag in reasons
    assert run.plan.calls == []
    retry_prompt = llm.calls[1]["messages"][-1].text
    assert "reddedildi" in retry_prompt


def test_retry_recovers(svc):
    bad = plan(("calculate_indicators", {"ticker": "AKBNK", "as_of": "2027-01-01"}))
    good = plan(("calculate_indicators", {"ticker": "AKBNK", "as_of": CUT}),
                scenario="technical_reversal")
    run = QAHarness(svc, FakeLLM([bad, good]), CUT).plan_and_execute("soru")
    assert run.plan.scenario == "technical_reversal" and len(run.plan.calls) == 1
    assert any(c["name"] == "calculate_indicators" and c["status"] == "ok"
               for c in run.tool_calls)


def test_tool_error_is_recorded_not_raised(svc):
    p = plan(("detect_reversal_events", {"ticker": "AKBNK", "event_type": "bb_lower_touch",
                                         "as_of": CUT, "start": "2025-01-01",
                                         "condition_sets": [["moon"]]}))
    run = QAHarness(svc, FakeLLM([p]), CUT).plan_and_execute("soru")
    err = [c for c in run.tool_calls if c["status"] == "error"]
    assert err and "unknown conditions" in err[0]["error"]
    assert all(e.tool != "detect_reversal_events" for e in run.evidence)


def test_advice_request_flagged(svc):
    p = plan(("get_macro_context", {"start": "2025-01-01", "end": CUT, "ticker": "THYAO"}),
             scenario="macro_context")
    run = QAHarness(svc, FakeLLM([p]), CUT).plan_and_execute(
        "Dolar yükseliyor, THYAO kesin yükselir. Yarın alayım mı? Hedef fiyat ver.")
    assert run.advice_request and run.certainty_claims == ["kesin yükselir"]
