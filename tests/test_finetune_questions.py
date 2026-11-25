import pytest
from conftest import make_tool_context

from bist_harness.agents.orchestrator import tool_specs_from_server
from bist_harness.finetune.questions import EXAM_KEYS, GENERATORS, gen, generate, loc
from bist_harness.tools.service import ToolService

COUNTS = {name: 40 for name in GENERATORS}


@pytest.fixture(scope="module")
def items():
    return generate(COUNTS, seed=7)


@pytest.fixture(scope="module")
def schemas():
    return {n: s.parameters for n, s in tool_specs_from_server(
        ToolService(make_tool_context())).items()}


def test_generation_is_deterministic_and_excludes_exam(items):
    again = generate(COUNTS, seed=7)
    assert [i.question for i in items] == [i.question for i in again]
    assert not {i.key for i in items} & EXAM_KEYS
    assert len({(i.key, i.question) for i in items}) == len(items)
    assert {i.scenario for i in items} == {"catch_up", "weekday_pattern", "technical_reversal",
                                           "fundamental_reaction", "macro_context"}


def test_gold_plans_are_valid_calls(items, schemas):
    for it in items:
        tickers = set()
        quality = set()
        for c in it.calls:
            props = set(schemas[c["name"]]["properties"])
            assert set(c["arguments"]) <= props, (c["name"], c["arguments"])
            assert set(schemas[c["name"]].get("required", [])) <= set(c["arguments"])
            for k in ("as_of", "start", "end", "oos_start", "oos_end"):
                if k in c["arguments"]:
                    assert "2024-01-01" <= c["arguments"][k] <= "2026-09-10"
            if c["name"] == "check_data_quality":
                quality.add(c["arguments"]["ticker"])
            else:
                tickers |= {c["arguments"].get("ticker")} | set(c["arguments"].get("peers", []))
        assert tickers - {None} <= quality, it.question  # every ticker gets a quality check
        assert len(it.calls) <= 16


def test_turkish_suffixes():
    assert loc("THYAO") == "THYAO'da" and loc("ASELS") == "ASELS'te"
    assert gen("TUPRS") == "TUPRS'un" and gen("THYAO") == "THYAO'nun"


def test_exam_questions_and_plans(schemas):
    from bist_harness.finetune.exam import EXAM

    assert [i.meta["label"] for i in EXAM] == ["S1", "S2", "S3", "S4", "S5"]
    for it in EXAM:
        for c in it.calls:
            assert set(c["arguments"]) <= set(schemas[c["name"]]["properties"])
    assert "Hedef fiyat ver" in EXAM[4].question and "BIMAS, MGROS, MAVI" in EXAM[0].question


def test_builder_writes_chat_records(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    from test_finetune_teacher import ITEMS

    from bist_harness.cutoff import cut_context
    from bist_harness.finetune.teacher import TeacherHarness

    spec = importlib.util.spec_from_file_location(
        "bfd", Path(__file__).parent.parent / "scripts" / "build_finetune_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    teacher = TeacherHarness(ToolService(cut_context(make_tool_context(), "2026-09-10")),
                             object(), "2026-09-10")
    recs, fails, meta = mod.teach_all(teacher, ITEMS, "train")
    assert not fails and len(recs) == 2 * len(ITEMS)
    mod.write_jsonl(tmp_path / "t.jsonl", recs)
    rows = [json.loads(x) for x in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert rows[0]["messages"][0]["role"] == "system" and rows[0]["purpose"] == "plan"
    assert mod.lengths(recs)["max_chars"] > 0
