import numpy as np
import pytest
from conftest import make_tool_context

from bist_harness.evidence.models import EvidenceBundle
from bist_harness.harness.demo import run_demo, screen_laggards
from bist_harness.harness.human_review import (
    CLIReviewer,
    PolicyReviewer,
    format_review_summary,
)
from bist_harness.memory.decision_log import DecisionRecord
from bist_harness.memory.store import MemoryStore
from bist_harness.tools.service import ToolService

AS_OF = "2026-10-16"


def record(**kw):
    base = dict(ticker="AKBNK", as_of=AS_OF, agent_conclusion="POTENTIAL_CATCH_UP_CANDIDATE",
                explanation="E1 ...", explanation_valid=True,
                backtest_result={"max_drawdown": -0.1, "few_trades_flag": False},
                evidence_bundle=EvidenceBundle(analysis_id="a", ticker="AKBNK", as_of=AS_OF,
                                               observed=[], committed=[]))
    base.update(kw)
    return DecisionRecord(**base)


def scripted(*answers):
    it = iter(answers)
    return lambda prompt: next(it)


def test_cli_reviewer_reject_requires_reason():
    out = []
    rev = CLIReviewer("hbs", scripted("x", "r", "", "drawdown too high"), out.append)
    assert rev(record()) == ("REJECT", "drawdown too high", None)
    assert "not investment advice" in out[0]


def test_cli_reviewer_modify_needs_allowed_state():
    rev = CLIReviewer("hbs", scripted("m", "few events", "BUY", "watch"), lambda s: None)
    assert rev(record()) == ("MODIFY", "few events", "WATCH")


def test_summary_lists_evidence_and_backtest():
    text = format_review_summary(record())
    assert "Agent conclusion" in text and "max drawdown -0.1" in text


@pytest.mark.parametrize("kw,expected", [
    ({}, "ACCEPT"),
    ({"backtest_result": {"max_drawdown": -0.4}}, "REJECT"),
    ({"backtest_result": {"max_drawdown": -0.1, "few_trades_flag": True}}, "MODIFY"),
    ({"explanation_valid": False}, "REJECT"),
])
def test_policy_reviewer(kw, expected):
    decision, reason, _ = PolicyReviewer()(record(**kw))
    assert decision == expected and reason


def lagging_bank_context():
    """AKBNK drifts down over the last 20 sessions while its bank peers rally."""
    ctx = make_tool_context()
    cols = ["open", "high", "low", "close", "adj_close"]
    for t, end in (("GARAN", 1.15), ("ISCTR", 1.12), ("YKBNK", 1.18), ("AKBNK", 0.97)):
        df = ctx.dataset.prices[t]
        df.loc[df.index[-20:], cols] = df[cols].iloc[-20:].mul(np.linspace(1, end, 20), axis=0)
    return ctx


def test_screen_and_end_to_end_demo():
    service = ToolService(lagging_bank_context())
    screen = screen_laggards(service, AS_OF)
    assert "AKBNK" in set(screen["ticker"])
    assert (screen["peer_median_ret"] > 0).all()
    store = MemoryStore(":memory:")
    out = run_demo(service, None, store, PolicyReviewer(), AS_OF, top=2)
    assert out.results
    for r in out.results:
        assert r.record.human_decision in ("ACCEPT", "MODIFY", "REJECT")
        assert store.get_decision(r.analysis_id)["workflow_trace"][-1] == "LOG_AND_CLOSE"
    akbnk = next(r for r in out.results if r.record.ticker == "AKBNK")
    assert akbnk.record.evidence_bundle.by_tag("laggard")
    assert out.replay.tool_outputs_match and out.replay.bundle_match
    assert out.replay.conclusion_match
