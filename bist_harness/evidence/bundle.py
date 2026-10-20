"""Evidence builder and deterministic analytical-state proposal.

Observed context: every scalar returned by the tools called during an analysis.
Committed evidence: the smaller set of statements, each generated from one tool output by a
fixed template, that justify the conclusion. The LLM may only cite committed evidence IDs; the
analytical state itself is proposed here by rules, not by the LLM.
"""

from __future__ import annotations

from collections.abc import Callable

from bist_harness.backtest.actions import Action
from bist_harness.evidence.models import (
    EvidenceBundle,
    EvidenceItem,
    ObservedFeature,
    ToolCallRecord,
)

TOOL_LAYER = {
    "get_stock_history": "technical", "get_index_history": "technical",
    "calculate_indicators": "technical", "detect_reversal_events": "pattern",
    "find_support_resistance": "technical", "rank_sector_relative_strength": "sector",
    "test_weekday_pattern": "pattern", "get_fundamental_metrics": "fundamental",
    "calculate_fundamental_change": "fundamental", "get_macro_context": "macro",
    "get_news_events": "news", "get_speech_features": "speech", "run_backtest": "backtest",
    "check_data_quality": "quality", "build_evidence_bundle": "quality",
}

LAG_THRESHOLD = -0.03
MIN_HISTORY_EVENTS = 20


def pp(x: float) -> float:
    """Fraction -> percentage points rounded to one decimal (the cited number)."""
    return round(100 * x, 1)


def _flatten(prefix: str, obj, out: list[tuple[str, object]]):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}.{k}" if prefix else k, v, out)
    elif isinstance(obj, (int, float, str, bool)) or obj is None:
        out.append((prefix, obj))


def observed_context(calls: list[ToolCallRecord]) -> list[ObservedFeature]:
    feats = []
    for c in calls:
        items: list[tuple[str, object]] = []
        _flatten("", c.output, items)
        for name, value in items:
            feats.append(ObservedFeature(name=f"{c.tool}.{name}", value=value,
                                         layer=TOOL_LAYER.get(c.tool, "quality"),
                                         source_call_id=c.call_id))
    return feats


# ---------------------------------------------------------------- evidence selectors
Selector = Callable[[ToolCallRecord], list[dict]]


def sel_sector(c: ToolCallRecord) -> list[dict]:
    o = c.output
    if o.get("lag_score") is None:
        return []
    lag = pp(o["lag_score"])
    out = []
    if o["lag_score"] <= LAG_THRESHOLD:
        out.append({"statement": f"Stock is {abs(lag)} percentage points behind its peer median "
                                 f"over {o['window']} days",
                    "values": {"lag_pp": abs(lag), "window": o["window"]},
                    "polarity": "supporting", "tags": ["laggard"]})
    if o.get("peer_median_ret") is not None:
        strong = o["peer_median_ret"] > 0
        out.append({"statement": f"Peer median return over {o['window']} days is "
                                 f"{pp(o['peer_median_ret'])}%",
                    "values": {"peer_median_pct": pp(o["peer_median_ret"])},
                    "polarity": "supporting" if strong else "contradicting",
                    "tags": ["sector_strong" if strong else "sector_weak"]})
    return out


def sel_indicators(c: ToolCallRecord) -> list[dict]:
    o = c.output
    out = []
    if o.get("kama_state"):
        good = o["kama_state"] in ("rising", "flattening")
        out.append({"statement": f"KAMA slope state is {o['kama_state']}",
                    "values": {"kama_slope_atr": round(o.get("kama_slope_atr", 0.0), 2)},
                    "polarity": "supporting" if good else "contradicting",
                    "tags": ["kama_" + o["kama_state"], "stabilizing" if good else
                             "deteriorating_trend"]})
    if o.get("st_state"):
        out.append({"statement": f"Supertrend state is {o['st_state']}", "values": {},
                    "polarity": "supporting" if o["st_state"] == "bullish" else "contradicting",
                    "tags": ["supertrend_" + o["st_state"]]})
    if o.get("cloud_position"):
        out.append({"statement": f"Price is {o['cloud_position']} the Ichimoku cloud",
                    "values": {}, "polarity": "neutral",
                    "tags": ["cloud_" + o["cloud_position"]]})
    if o.get("rsi") is not None:
        out.append({"statement": f"RSI(14) is {round(o['rsi'], 1)}",
                    "values": {"rsi": round(o["rsi"], 1)}, "polarity": "neutral",
                    "tags": ["rsi_low" if o["rsi"] <= 35 else "rsi_high" if o["rsi"] >= 65
                             else "rsi_neutral"]})
    return out


def sel_reversal_history(c: ToolCallRecord) -> list[dict]:
    o = c.output
    if not o.get("n_events"):
        return []
    n, k = int(o["n_events"]), int(o["n_success"])
    enough = n >= MIN_HISTORY_EVENTS
    good = enough and k / n > 0.5
    return [{"statement": f"{o['event_type']} historically succeeded {k}/{n} comparable "
                          f"events over {o['horizon']} days",
             "values": {"n_success": k, "n_events": n, "horizon": o["horizon"]},
             "polarity": "supporting" if good else "neutral",
             "tags": ["reversal_history_supportive" if good else "reversal_history_weak"]
             + ([] if enough else ["few_events"])}]


def sel_fundamental(c: ToolCallRecord) -> list[dict]:
    o = c.output
    out = []
    rev, ebitda = o.get("revenue_growth_ytd"), o.get("ebitda_growth_ytd")
    if rev is not None and ebitda is not None:
        improving = rev > 0 and ebitda > 0
        out.append({"statement": f"Revenue and EBITDA YTD growth were {pp(rev)}% and "
                                 f"{pp(ebitda)}% in {o.get('fiscal_period')}",
                    "values": {"revenue_growth_pct": pp(rev), "ebitda_growth_pct": pp(ebitda)},
                    "polarity": "supporting" if improving else "contradicting",
                    "tags": ["fundamentals_improving" if improving
                             else "fundamentals_deteriorating"]})
    nd = o.get("net_debt_to_ebitda_chg")
    if nd is not None:
        out.append({"statement": f"Net Debt/EBITDA changed by {round(nd, 2)}x",
                    "values": {"net_debt_to_ebitda_chg": round(nd, 2)},
                    "polarity": "supporting" if nd < 0 else "contradicting",
                    "tags": ["leverage_down" if nd < 0 else "leverage_up"]})
    return out


def sel_macro(c: ToolCallRecord) -> list[dict]:
    regime = c.output.get("regime", {})
    hard = bool(regime.get("hard_risk"))
    return [{"statement": "Macro regime flagged as hard-risk" if hard
             else "Macro regime not flagged as hard-risk", "values": {},
             "polarity": "contradicting" if hard else "supporting",
             "tags": ["macro_hard_risk" if hard else "macro_ok"]}]


def sel_backtest(c: ToolCallRecord) -> list[dict]:
    o = c.output
    if o.get("excess_vs_xu100") is None:
        return []
    beat = o["excess_vs_xu100"] > 0 and not o.get("few_trades_flag", True)
    return [{"statement": f"Backtest variant {o.get('variant')} returned "
                          f"{pp(o['cumulative_return'])}% after costs vs XU100 difference "
                          f"{pp(o['excess_vs_xu100'])} percentage points "
                          f"({o.get('n_trades')} trades)",
             "values": {"cumulative_return_pct": pp(o["cumulative_return"]),
                        "excess_pp": pp(o["excess_vs_xu100"]),
                        "n_trades": o.get("n_trades", 0),
                        "max_drawdown_pct": pp(o.get("max_drawdown", 0.0))},
             "polarity": "supporting" if beat else "contradicting",
             "tags": ["backtest_supportive" if beat else "backtest_not_supportive"]
             + (["few_trades"] if o.get("few_trades_flag") else [])}]


def sel_news(c: ToolCallRecord) -> list[dict]:
    events = c.output.get("events", [])
    if not events:
        return []
    return [{"statement": f"{len(events)} timestamped news/disclosure events in the lookback",
             "values": {"n_news": len(events)}, "polarity": "neutral", "tags": ["news_context"]}]


def sel_speech(c: ToolCallRecord) -> list[dict]:
    verified = [cl for cl in c.output.get("claims", []) if cl.get("status") == "verified"]
    return [{"statement": f"Verified expert claim: {cl['text']}", "values": {},
             "polarity": "neutral", "tags": ["speech_verified"]} for cl in verified]


SELECTORS: dict[str, Selector] = {
    "rank_sector_relative_strength": sel_sector,
    "calculate_indicators": sel_indicators,
    "detect_reversal_events": sel_reversal_history,
    "calculate_fundamental_change": sel_fundamental,
    "get_macro_context": sel_macro,
    "run_backtest": sel_backtest,
    "get_news_events": sel_news,
    "get_speech_features": sel_speech,
}


def detect_contradictions(items: list[EvidenceItem]) -> list[str]:
    tags = {t for e in items for t in e.tags}
    out = []
    if "laggard" in tags and "fundamentals_deteriorating" in tags:
        out.append("Laggard with deteriorating fundamentals: structural rather than temporary")
    if "stabilizing" in tags and "supertrend_bearish" in tags:
        out.append("KAMA stabilizing while Supertrend remains bearish")
    if "fundamentals_improving" in tags and "deteriorating_trend" in tags:
        out.append("Positive fundamental change with a weak technical state")
    if "backtest_supportive" in tags and "macro_hard_risk" in tags:
        out.append("Historical backtest supportive but current macro regime is hard-risk")
    return out


def propose_state(items: list[EvidenceItem], gate_status: str | None) -> tuple[Action, list[str]]:
    """Deterministic mapping from committed evidence (and gate) to the finite action space."""
    tags = {t for e in items for t in e.tags}
    if gate_status in ("HARD_BLOCK", "ANALYSIS_UNSAFE"):
        return Action.ANALYSIS_UNSAFE, [f"quality gate {gate_status}"]
    if gate_status == "INVESTIGATE":
        return Action.INVESTIGATE, ["quality gate requests investigation"]
    reasons = []
    if "laggard" in tags and "sector_strong" in tags:
        if "fundamentals_deteriorating" in tags:
            return Action.REJECT_SIGNAL, ["structural laggard: fundamentals deteriorating"]
        if "macro_hard_risk" in tags:
            return Action.WATCH, ["laggard in strong sector but macro hard-risk"]
        if "stabilizing" in tags and "backtest_supportive" in tags:
            reasons = ["laggard in strong sector", "technical stabilization",
                       "backtest supportive after costs"]
            if "fundamentals_improving" not in tags and "leverage_down" not in tags:
                reasons.append("fundamentals not confirmed")
            return Action.POTENTIAL_CATCH_UP_CANDIDATE, reasons
        return Action.WATCH, ["laggard in strong sector without technical/backtest support"]
    if "reversal_history_supportive" in tags and "backtest_supportive" in tags:
        return Action.TECHNICAL_REVERSAL_CANDIDATE, ["supportive reversal history and backtest"]
    if "fundamentals_improving" in tags and "leverage_down" in tags:
        return Action.FUNDAMENTAL_IMPROVEMENT_CANDIDATE, ["growth and deleveraging"]
    return Action.HOLD, ["no candidate condition met"]


def build_evidence_bundle(
    analysis_id: str,
    ticker: str,
    as_of: str,
    calls: list[ToolCallRecord],
    gate_status: str | None = None,
    warnings: list[str] | None = None,
) -> EvidenceBundle:
    committed: list[EvidenceItem] = []
    seen: set[tuple] = set()
    for c in calls:
        selector = SELECTORS.get(c.tool)
        if selector is None:
            continue
        for item in selector(c):
            key = (item["statement"], tuple(sorted(item["values"].items())))
            if key in seen:  # the same fact from a repeated tool call is committed once
                continue
            seen.add(key)
            committed.append(EvidenceItem(id=f"E{len(committed) + 1}", layer=TOOL_LAYER[c.tool],
                                          source_call_id=c.call_id, source_tool=c.tool, **item))
    state, reasons = propose_state(committed, gate_status)
    return EvidenceBundle(
        analysis_id=analysis_id, ticker=ticker, as_of=as_of,
        observed=observed_context(calls), committed=committed,
        warnings=list(warnings or []), contradictions=detect_contradictions(committed),
        proposed_state=state.value, state_reasons=reasons,
    )
