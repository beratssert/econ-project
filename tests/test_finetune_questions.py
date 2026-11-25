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
