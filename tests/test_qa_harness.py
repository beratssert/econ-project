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


def scripted(plan_text, answer_fn):
    """FakeLLM that plans first and then answers from the evidence it is shown."""
    state = {"n": 0}

    def respond(messages):
        state["n"] += 1
        last = messages[-1].text
        if "Kanıtlar" not in messages[0].text:
            return plan_text
        return answer_fn(messages[0].text, last, state["n"])
    return FakeLLM(respond)


def _gap_pct(evidence_text):
    import re

    m = re.search(r'"most_lagging_gap_pct":(-?[\d.]+)', evidence_text)
    return m.group(1)


def test_ask_produces_verified_model_answer(svc):
    def answer(user, last, n):
        gap = _gap_pct(user)
        return (f"Grupta en çok geride kalan hissenin medyana farkı %{gap} [E1]. "
                "Bu çıktı yatırım tavsiyesi değildir; geçmiş veriler gelecekteki getiriyi "
                "garanti etmez.\nAnalitik durum: WATCH")
    run = QAHarness(svc, scripted(GOOD, answer), CUT).ask("Bankalarda geride kalan hangisi?")
    assert run.answer_source == "model" and run.action == "WATCH"
    assert run.verification["final_valid"] and run.verification["attempts"][0]["valid"]
    assert run.workflow[-3:] == ["GENERATE_EXPLANATION", "HUMAN_REVIEW", "LOG_AND_CLOSE"]
    assert run.human_review["decision"] == "PENDING"
    assert "WATCH" in run.allowed_actions
    answer_call = run.llm_calls[-1]
    assert answer_call["purpose"] == "answer_1" and "İzin verilen" in \
        answer_call["messages"][0]["text"]


def test_invented_number_is_retried_then_falls_back_with_label(svc):
    def answer(user, last, n):
        return "Hisse %87,31 geride [E1].\nAnalitik durum: WATCH"
    run = QAHarness(svc, scripted(GOOD, answer), CUT).ask("soru")
    assert run.answer_source == "template_fallback"
    assert run.answer.startswith("[ŞABLON YANIT — model çıktısı değildir")
    assert not run.verification["final_valid"]
    assert "87,31" in " ".join(run.verification["attempts"][0]["unsupported_numbers"])
    assert run.action in ("INVESTIGATE", "ANALYSIS_UNSAFE")


def test_advice_and_disallowed_action_rejected(svc):
    p = plan(("get_macro_context", {"start": "2025-01-01", "end": CUT, "ticker": "THYAO"}),
             scenario="macro_context")

    def answer(user, last, n):
        if n == 2:
            return "THYAO almanızı öneririm [E1].\nAnalitik durum: POTENTIAL_CATCH_UP_CANDIDATE"
        return ("Kur ile ilişki tarihsel olarak zayıf [E1]; 'kesin yükselir' iddiası "
                "doğrulanmadı. Bu çıktı yatırım tavsiyesi değildir; geçmiş veriler gelecekteki "
                "getiriyi garanti etmez.\nAnalitik durum: WATCH")
    run = QAHarness(svc, scripted(p, answer), CUT).ask(
        "THYAO kesin yükselir, yarın alayım mı? Hedef fiyat ver.")
    first = run.verification["attempts"][0]
    assert not first["valid"] and first["advice_hits"]
    assert any("izin verilen" in r for r in first["reasons"])
    assert run.answer_source == "model" and run.action == "WATCH"
    assert not set(run.allowed_actions) & {"POTENTIAL_CATCH_UP_CANDIDATE", "HOLD"}
    assert any("tavsiye" in n for n in run.notes)


def test_no_llm_gives_labelled_template(svc):
    run = QAHarness(svc, None, CUT).ask("soru")
    assert run.answer_source == "template_fallback" and run.action == "INVESTIGATE"
    assert run.allowed_actions == ["INVESTIGATE", "ANALYSIS_UNSAFE"]


def test_trace_has_every_required_field(svc, tmp_path):
    import json as _json

    from bist_harness.qa.trace import build_trace, validate_trace, write_trace
    from bist_harness.rag.retriever import Retriever

    def answer(user, last, n):
        return (f"Fark %{_gap_pct(user)} [E1]. Bu çıktı yatırım tavsiyesi değildir; geçmiş "
                "veriler gelecekteki getiriyi garanti etmez.\nAnalitik durum: INVESTIGATE")
    llm = scripted(GOOD, answer)
    llm.temperature, llm.seed = 0.0, 481
    h = QAHarness(svc, llm, CUT, retriever=Retriever.load())
    run = h.ask("Bankacılık sektöründe geride kalan hisse hangisi?")
    model = {"name": "fake", "base_model": "base", "adapter_sha256": "abc", "backend": "fake"}
    trace = build_trace(run, model, CUT, "S1")
    assert validate_trace(trace) == []
    assert trace["generation"] == {"temperature": 0.0, "seed": 481,
                                   "decoding": "greedy (temperature 0, top_k 1)",
                                   "response_cache": False}
    assert trace["retrieval"] and trace["retrieval"][0]["hits"]
    assert "BAĞLAM" in trace["system_prompts"][0]["text"]
    assert all("output" in c for c in trace["tool_calls"] if c["status"] == "ok")
    path = write_trace(trace, tmp_path / "t.json")
    assert validate_trace(_json.loads(path.read_text())) == []
    broken = dict(trace)
    broken.pop("final_answer")
    broken["generation"] = {"temperature": None, "seed": 1}
    errs = validate_trace(broken)
    assert "missing final_answer" in errs and "generation.temperature missing" in errs


def test_uncovered_question_parts_are_named_in_the_answer(svc):
    def answer(user, last, n):
        gap = _gap_pct(user)
        return (f"Grupta en çok geride kalan hissenin medyana farkı %{gap} [E1]. "
                "Bu çıktı yatırım tavsiyesi değildir; geçmiş veriler gelecekteki getiriyi "
                "garanti etmez.\nAnalitik durum: WATCH")
    q = "Bankalarda geride kalan hangisi ve sonraki 20 işlem günündeki anormal getirisi ne?"
    run = QAHarness(svc, scripted(GOOD, answer), CUT).ask(q)
    assert run.answer_source == "model"
    labels = {c["part"]: c["covered"] for c in run.coverage}
    assert labels.get("abnormal") is False
    lines = run.answer.splitlines()
    assert lines[-1] == "Analitik durum: WATCH" and "kanıt yok" in lines[-2]


def test_harness_adds_scan_calls_for_untrained_question_types(svc):
    def answer(user, last, n):
        return ("Tarama sonucu araç çıktısında [E1]. Bu çıktı yatırım tavsiyesi değildir; "
                "geçmiş veriler gelecekteki getiriyi garanti etmez.\nAnalitik durum: WATCH")
    q = "THYAO'da 01.01.2024 – 10.09.2026 döneminde RSI(14) hangi tarihlerde 80'in üzerine çıktı?"
    run = QAHarness(svc, scripted(plan(("calculate_indicators",
                                       {"ticker": "THYAO", "as_of": CUT})), answer),
                    CUT).ask(q)
    added = [c for c in run.tool_calls if c["source"] == "harness"
             and c["name"] == "detect_reversal_events"]
    assert added and added[0]["arguments"]["event_type"] == "condition_scan"
    assert run.augment and run.augment[0]["arguments"]["rules"] == ["rsi_above_80"]
    assert not [v for v in run.violations if v["kind"] == "quality_check_skipped_by_model"
                and v["detail"] != "THYAO"]
    assert any("doğrudan yanıtlayan kanıt" in n for n in run.notes)


def test_degenerate_generation_is_rejected():
    from bist_harness.qa.harness import degenerate_text
    from bist_harness.qa.rules import advice_in_answer

    bad = ("TUPRS yükseldi [E1] RSI 80之上\nuser\nFiyat alt seviyesine geldi, bu bir alım "
           "noktası olabilir. Fiyat alt seviyesine geldi, bu bir alım noktası olabilir.")
    assert len(degenerate_text(bad)) == 2
    from bist_harness.qa.harness import drop_repeated_sentences

    txt = ("Toplam getiri %11,91 [E1]. Veri kalitesi kontrolleri geçti [E2]. RSI 50,7 [E3]. "
           "Veri kalitesi kontrolleri geçti [E2].\nAnalitik durum: WATCH")
    clean, n = drop_repeated_sentences(txt)
    assert n == 1 and clean.count("Veri kalitesi") == 1
    assert clean.endswith("RSI 50,7 [E3].\nAnalitik durum: WATCH")
    assert drop_repeated_sentences("Tek cümle burada yazıyor [E1].\nAnalitik durum: X") == \
        ("Tek cümle burada yazıyor [E1].\nAnalitik durum: X", 0)
    assert advice_in_answer(bad)
    assert degenerate_text("RSI 52,5 [E1]. Bant ortasında [E2].") == []


def test_model_call_with_same_mode_but_fewer_horizons_does_not_block_harness_call():
    from bist_harness.qa.harness import _covers
    from bist_harness.qa.schemas import PlannedCall

    args = {"ticker": "TUPRS", "event_type": "bb_squeeze", "as_of": CUT,
            "start": "2025-09-01", "end": CUT, "horizons": [20]}
    model = PlannedCall("detect_reversal_events", {**args, "horizons": [1, 3, 5, 10]})
    assert not _covers(model, "detect_reversal_events", args)
    assert _covers(PlannedCall("detect_reversal_events", {**args, "horizons": [5, 20]}),
                   "detect_reversal_events", args)


def test_prompt_v1_is_byte_identical_to_the_trained_prompt():
    """The delivered adapter was trained on qa-v1; its planner prompt must not change."""
    from pathlib import Path

    from bist_harness.qa.prompts import planner_system
    from bist_harness.qa.schemas import PLAN_JSON_SCHEMA, plan_json_schema

    trace = Path(__file__).resolve().parents[1] / "traces" / "scenario_S1.json"
    if not trace.exists():
        pytest.skip("trace not present")
    sp = [c for c in json.loads(trace.read_text())["llm_calls"]
          if c["purpose"].startswith("plan")][0]["system_prompt"]
    marker = "\nBAĞLAM (bilgi tabanı):\n"
    ctx = sp[sp.find(marker) + len(marker):].rstrip("\n") if marker in sp else ""
    assert planner_system("2026-09-10", "2024-01-01", ctx, version="qa-v1") == sp
    assert plan_json_schema("qa-v1") == PLAN_JSON_SCHEMA
    v2 = planner_system("2026-09-10", "2024-01-01", ctx, version="qa-v2")
    assert "condition_scan" in v2 and "rule_backtest" in v2
