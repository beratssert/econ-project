"""Human-in-the-loop review (assignment section 27).

The reviewer evaluates the educational analytical conclusion and can ACCEPT, MODIFY (to another
allowed analytical state) or REJECT it, always with a reason. A conclusion is never converted
into a market order; the decision is only recorded for decision memory and replay.
"""

from __future__ import annotations

from collections.abc import Callable

from bist_harness.backtest.actions import Action, parse_action
from bist_harness.memory.decision_log import DecisionRecord

MAX_DRAWDOWN_LIMIT = -0.25


def format_review_summary(record: DecisionRecord) -> str:
    b = record.evidence_bundle
    lines = [
        "=" * 72,
        f"Analysis {record.analysis_id} | {record.ticker} ({record.sector}) | as of "
        f"{record.as_of}",
        f"Agent conclusion (educational state): {record.agent_conclusion}",
        f"Quality gate: {record.gate_status}",
        "-" * 72,
        "Committed evidence:",
    ]
    if b is not None:
        lines += [f"  {e.id} [{e.layer}] {e.statement}" for e in b.committed]
        if b.contradictions:
            lines += ["Contradictions:"] + [f"  - {c}" for c in b.contradictions]
        if b.warnings:
            lines += ["Warnings:"] + [f"  - {w}" for w in b.warnings]
    bt = record.backtest_result or {}
    if bt:
        lines.append(f"Backtest {record.strategy_variant}: cumulative "
                     f"{bt.get('cumulative_return')} | max drawdown {bt.get('max_drawdown')} | "
                     f"trades {bt.get('n_trades')} | vs XU100 {bt.get('excess_vs_xu100')}")
    lines += ["-" * 72, "Explanation:", record.explanation or "(none)", "-" * 72,
              record.disclaimer, "=" * 72]
    return "\n".join(lines)


class CLIReviewer:
    """Interactive reviewer; input/output functions are injectable for tests."""

    def __init__(self, name: str = "human", input_fn: Callable[[str], str] = input,
                 output_fn: Callable[[str], None] = print):
        self.name = name
        self._in = input_fn
        self._out = output_fn

    def __call__(self, record: DecisionRecord) -> tuple[str, str, str | None]:
        self._out(format_review_summary(record))
        choices = {"a": "ACCEPT", "m": "MODIFY", "r": "REJECT"}
        decision = None
        while decision is None:
            decision = choices.get(self._in("Decision [a]ccept / [m]odify / [r]eject: ")
                                   .strip().lower()[:1])
        reason = ""
        while not reason.strip():
            reason = self._in("Reason (required): ")
        modified = None
        if decision == "MODIFY":
            while modified is None:
                raw = self._in(f"New analytical state {[a.value for a in Action]}: ")
                try:
                    modified = parse_action(raw).value
                except ValueError:
                    self._out("Not an allowed analytical state.")
        return decision, reason.strip(), modified


class PolicyReviewer:
    """Deterministic stand-in reviewer for automated experiments (harness version E)."""

    name = "policy-reviewer"

    def __call__(self, record: DecisionRecord) -> tuple[str, str, str | None]:
        bt = record.backtest_result or {}
        b = record.evidence_bundle
        if bt.get("max_drawdown") is not None and bt["max_drawdown"] < MAX_DRAWDOWN_LIMIT:
            return "REJECT", "historical maximum drawdown is too high", None
        if bt.get("few_trades_flag"):
            return "MODIFY", "too few historical trades to support a candidate state", \
                Action.WATCH.value
        if b is not None and b.contradictions:
            return "MODIFY", "unresolved contradictions in the evidence", \
                Action.INVESTIGATE.value
        if not record.explanation_valid:
            return "REJECT", "explanation could not be verified", None
        return "ACCEPT", "evidence, backtest and gate are consistent", None
