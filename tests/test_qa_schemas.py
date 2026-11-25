import pytest

from bist_harness.qa.prompts import answer_system, planner_system
from bist_harness.qa.schemas import PlanParseError, parse_action, parse_plan


def test_parse_plan_tolerates_fences_and_prose():
    text = ('Plan:\n```json\n{"scenario": "catch_up", "calls": [{"name": '
            '"rank_sector_relative_strength", "arguments": {"as_of": "2026-09-10", '
            '"peers": ["BIMAS", "MGROS"]}}]}\n```')
    plan = parse_plan(text)
    assert plan.scenario == "catch_up"
    assert plan.calls[0].arguments["peers"] == ["BIMAS", "MGROS"]
    assert parse_plan(plan.to_json()).to_dict() == plan.to_dict()


def test_parse_plan_unknown_scenario_and_errors():
    assert parse_plan('{"scenario": "x", "calls": []}').scenario == "general"
    with pytest.raises(PlanParseError):
        parse_plan("no json here")
    with pytest.raises(PlanParseError):
        parse_plan('{"scenario": "general"}')
    with pytest.raises(PlanParseError):
        parse_plan('{"calls": [{"name": "x", "arguments": [1]}]}')
    text = '{"calls": [{"name": "a", "arguments": {"s": "}"}}]} trailing }'
    assert parse_plan(text).calls[0].arguments == {"s": "}"}


def test_parse_action_takes_last_allowed_line():
    assert parse_action("x\nAnalitik durum: WATCH") == "WATCH"
    assert parse_action("Analitik durum: **investigate**") == "INVESTIGATE"
    assert parse_action("Analitik durum: BUY") is None
    assert parse_action("no line") is None


def test_prompts_render():
    p = planner_system("2026-09-10", "2024-01-01", "kural")
    assert "2026-09-10" in p and "check_data_quality" in p and "kural" in p
    a = answer_system(["WATCH", "INVESTIGATE"])
    assert "WATCH, INVESTIGATE" in a and "Analitik durum" in a
