"""Finite educational action space (assignment section 17).

These are analytical states, not orders. BUY/SELL exist only as backtest labels.
"""

from __future__ import annotations

from enum import StrEnum


class Action(StrEnum):
    HOLD = "HOLD"
    WATCH = "WATCH"
    INVESTIGATE = "INVESTIGATE"
    POTENTIAL_CATCH_UP_CANDIDATE = "POTENTIAL_CATCH_UP_CANDIDATE"
    TECHNICAL_REVERSAL_CANDIDATE = "TECHNICAL_REVERSAL_CANDIDATE"
    FUNDAMENTAL_IMPROVEMENT_CANDIDATE = "FUNDAMENTAL_IMPROVEMENT_CANDIDATE"
    REJECT_SIGNAL = "REJECT_SIGNAL"
    ANALYSIS_UNSAFE = "ANALYSIS_UNSAFE"


class BacktestLabel(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


CANDIDATE_ACTIONS = {
    Action.POTENTIAL_CATCH_UP_CANDIDATE,
    Action.TECHNICAL_REVERSAL_CANDIDATE,
    Action.FUNDAMENTAL_IMPROVEMENT_CANDIDATE,
}


def parse_action(value: str) -> Action:
    """Map free text to the finite action space; anything else is rejected."""
    try:
        return Action(value.strip().upper())
    except ValueError as exc:
        raise ValueError(f"{value!r} is not an allowed action") from exc
