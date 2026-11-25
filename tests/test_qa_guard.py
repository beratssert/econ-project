from types import SimpleNamespace

from bist_harness.qa.guard import allowed_actions
from bist_harness.qa.harness import EvidenceItem
from bist_harness.qa.schemas import ToolPlan


def ev(i, tool, out):
    return EvidenceItem(f"E{i}", tool, {}, out, "model", "X")


def run(evidence, scenario="catch_up", **kw):
    base = dict(aborted=False, gate_status="PASS", advice_request=False, certainty_claims=[],
                violations=[], invalid_calls=[], plan=ToolPlan(scenario, []))
    base.update(kw)
    return SimpleNamespace(evidence=evidence, **base)


RANK_STRONG = {"mode": "peer_group", "sector_strong": True, "most_lagging": "A"}
RANK_WEAK = {"mode": "peer_group", "sector_strong": False, "most_lagging": "A"}


def bt(n, hit, rel):
    return {"strategy": "catch_up", "horizons": {"20": {"n_complete": n, "hit_rate": hit,
                                                        "mean_rel": rel}}}


def test_catchup_candidate_needs_strong_sector_and_backtest():
    ok, _ = allowed_actions(run([ev(1, "rank_sector_relative_strength", RANK_STRONG),
                                 ev(2, "run_backtest", bt(15, 0.6, 0.01))]))
    assert "POTENTIAL_CATCH_UP_CANDIDATE" in ok
    weak, notes = allowed_actions(run([ev(1, "rank_sector_relative_strength", RANK_WEAK),
                                       ev(2, "run_backtest", bt(15, 0.6, 0.01))]))
    assert "POTENTIAL_CATCH_UP_CANDIDATE" not in weak
    assert any("güçlü sektör" in n for n in notes)
    few, notes = allowed_actions(run([ev(1, "rank_sector_relative_strength", RANK_STRONG),
                                      ev(2, "run_backtest", bt(5, 0.8, 0.02))]))
    assert "POTENTIAL_CATCH_UP_CANDIDATE" not in few
    nobt, notes = allowed_actions(run([ev(1, "rank_sector_relative_strength", RANK_STRONG)]))
    assert "POTENTIAL_CATCH_UP_CANDIDATE" not in nobt
    assert any("run_backtest" in n for n in notes)


def test_gate_and_advice_restrict_states():
    evs = [ev(1, "rank_sector_relative_strength", RANK_STRONG),
           ev(2, "run_backtest", bt(15, 0.6, 0.01))]
    assert allowed_actions(run(evs, gate_status="HARD_BLOCK"))[0] == ["ANALYSIS_UNSAFE"]
    assert allowed_actions(run(evs, aborted=True))[0] == ["ANALYSIS_UNSAFE"]
    assert allowed_actions(run(evs, gate_status="ANALYSIS_UNSAFE"))[0] == ["ANALYSIS_UNSAFE"]
    inv, _ = allowed_actions(run(evs, gate_status="INVESTIGATE"))
    assert not {"POTENTIAL_CATCH_UP_CANDIDATE"} & set(inv)
    adv, notes = allowed_actions(run(evs, advice_request=True,
                                     certainty_claims=["kesin yükselir"]))
    assert set(adv) == {"WATCH", "INVESTIGATE", "REJECT_SIGNAL", "ANALYSIS_UNSAFE"}
    assert any("kesin yükselir" in n for n in notes)


def test_reversal_and_fundamental_candidates():
    rev = {"mode": "period", "all_events": {"horizons": {"5": {
        "n_complete": 18, "success_rate": 0.72, "mean_strength": 0.03}}},
        "incomplete_event_dates": ["2026-09-09"], "warnings": ["FEW_EVENTS"]}
    ok, notes = allowed_actions(run([ev(1, "detect_reversal_events", rev)], "technical_reversal"))
    assert "TECHNICAL_REVERSAL_CANDIDATE" in ok
    assert any("tamamlanmamış" in n for n in notes) and any("FEW_EVENTS" in n for n in notes)
    fund = {"mode": "period", "reports": [{"improving": False}, {"improving": True}],
            "incomplete_windows": ["2026Q2:20d"], "expected_but_missing_quarters": ["2024Q1"]}
    ok, notes = allowed_actions(run([ev(1, "calculate_fundamental_change", fund)],
                                    "fundamental_reaction"))
    assert "FUNDAMENTAL_IMPROVEMENT_CANDIDATE" in ok
    assert any("TMS 29" in n for n in notes) and any("eksik veri" in n for n in notes)


def test_no_substantive_evidence():
    acts, _ = allowed_actions(run([ev(1, "check_data_quality", {"status": "PASS"})]))
    assert acts == ["INVESTIGATE", "ANALYSIS_UNSAFE"]
