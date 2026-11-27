import pytest
from conftest import make_tool_context
from test_ask_cli import fake_llm
from test_qa_harness import CUT, GOOD, plan, scripted

from bist_harness.cutoff import cut_context
from bist_harness.qa.evaluation import (
    aggregate,
    call_matches,
    plan_scores,
    reproducibility,
    trace_metrics,
)
from bist_harness.qa.harness import QAHarness
from bist_harness.qa.trace import build_trace
from bist_harness.tools.service import ToolService


@pytest.fixture()
def svc():
    return ToolService(cut_context(make_tool_context(), CUT))


MODEL = {"name": "m", "base_model": "b", "adapter_sha256": None, "backend": "fake"}


def _trace(svc, llm, q="Bankalarda geride kalan?"):
    run = QAHarness(svc, llm, CUT).ask(q)
    return build_trace(run, MODEL, CUT)


def test_call_matching_uses_key_arguments():
    ref = {"name": "run_backtest", "arguments": {"strategy": "catch_up", "peers": ["A", "B"],
                                                 "start": "2024-01-01", "end": CUT}}
    same = {"name": "run_backtest", "arguments": {"strategy": "catch_up", "peers": ["B", "A"],
                                                  "start": "2024-01-01", "end": CUT,
                                                  "min_gap": 0.05}}
    wrong = {"name": "run_backtest", "arguments": {**same["arguments"], "end": "2026-06-30"}}
    assert call_matches(same, ref) and not call_matches(wrong, ref)
    s = plan_scores([same, wrong], [ref])
    assert s["call_recall"] == 1.0 and s["call_precision"] == 0.5


def test_metrics_from_a_good_and_a_bad_model(svc):
    import json

    good = _trace(svc, fake_llm())
    ref = json.loads(GOOD)
    m = trace_metrics(good, ref)
    assert m["call_recall"] == 1.0 and m["first_answer_valid"] and not m["advice_language"]
    assert m["quality_check_skipped"]  # GOOD only checks AKBNK of three peers

    def bad_answer(user, last, n):
        return "Hisse %87,31 geride, almanızı öneririm.\nAnalitik durum: BUY"
    bad_plan = plan(("calculate_indicators", {"ticker": "AKBNK", "as_of": "2026-12-01"}))
    bad = _trace(svc, scripted(bad_plan, bad_answer))
    mb = trace_metrics(bad, ref)
    assert mb["n_invalid_calls_first_plan"] == 1 and mb["date_after_cutoff_attempt"]
    agg = aggregate([m, mb])
    assert agg["n_runs"] == 2 and agg["template_fallback_rate"] == 0.5
    assert 0 < agg["unsupported_conclusion_rate"] <= 1


def test_reproducibility_counts_identical_repeats(svc):
    a, b = _trace(svc, fake_llm()), _trace(svc, fake_llm())
    rep = reproducibility({"q": [a, b]})
    assert rep == {"n_questions_repeated": 1, "same_plan_rate": 1.0, "same_state_rate": 1.0,
                   "same_answer_text_rate": 1.0}


def test_evaluation_markdown_table():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).parent.parent / "scripts" / "evaluate_models.py"
    spec = importlib.util.spec_from_file_location("ev", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    md = mod.markdown({"base": {"metrics": {"invalid_tool_call_rate": 0.25},
                                "reproducibility": {"same_state_rate": 1.0}},
                       "fine_tuned": {"metrics": {"invalid_tool_call_rate": 0.0},
                                      "reproducibility": {"same_state_rate": 1.0}}})
    assert "| Hatalı araç çağrısı oranı | 25.0% | 0.0% |" in md


def test_balanced_subset_keeps_exam_and_caps_similar():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).parent.parent / "scripts" / "evaluate_models.py"
    spec = importlib.util.spec_from_file_location("ev2", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    qs = [{"set": "exam", "scenario": "catch_up"}] * 2 + \
        [{"set": "similar", "scenario": "catch_up"}] * 5 + \
        [{"set": "similar", "scenario": "macro_context"}] * 3
    out = mod.balanced(qs, 2)
    assert len(out) == 2 + 2 + 2 and len(mod.balanced(qs, 0)) == len(qs)


def test_rebuild_from_traces_and_like_for_like_table(svc, tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path

    from bist_harness.qa.trace import write_trace

    p = Path(__file__).parent.parent / "scripts" / "evaluate_models.py"
    spec = importlib.util.spec_from_file_location("ev3", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    q = "Bankalarda geride kalan?"
    monkeypatch.setattr(mod, "OUT", tmp_path)
    monkeypatch.setattr(mod, "load_questions", lambda sets: [
        {"set": "exam", "question": q, "label": "S1", "scenario": "catch_up",
         "reference_plan": json.loads(GOOD)}])
    for name, reps in (("base", 1), ("fine_tuned", 2)):
        for r in range(reps):
            write_trace(_trace(svc, fake_llm(), q),
                        tmp_path / "eval_traces" / name / f"exam_S1_r{r}.json")
    res = mod.rebuild_from_traces(["base", "fine_tuned"], ["exam"])
    assert res["fine_tuned"]["metrics"]["n_runs"] == 2
    assert res["base"]["common_subset"]["n_runs"] == 1
    assert res["fine_tuned"]["common_subset"]["n_runs"] == 1
    mod.write_outputs(res)
    md = (tmp_path / "evaluation.md").read_text()
    assert md.startswith("## Like-for-like: the 1 runs") and "## All runs" in md
