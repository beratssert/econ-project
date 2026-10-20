"""Decision-log and replay demonstration (assignment sections 27, 28 and 36).

    python scripts/run_decision_log_demo.py   # writes reports/decision_log_replay_demo.md

Runs the section-33 question with the real LLM, the deterministic policy reviewer, deterministic
replay and two regenerations, plus a labelled fault-injection run that shows the safe-failure
path (HARD_BLOCK -> ABORTED -> LOG_AND_CLOSE).
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from bist_harness.agents.orchestrator import Orchestrator
from bist_harness.agents.specialists import AnalysisRequest
from bist_harness.harness.demo import QUESTION, run_demo
from bist_harness.harness.human_review import PolicyReviewer
from bist_harness.llm import GeminiClient, ResponseCache
from bist_harness.memory.decision_log import replay_analysis
from bist_harness.memory.store import MemoryStore
from bist_harness.settings import PROJECT_ROOT
from bist_harness.tools.context import load_tool_context
from bist_harness.tools.service import ToolService

TEAM = "Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620"
AS_OF = "2026-06-15"


def quote(text: str | None) -> str:
    return "\n".join(f"> {line}" for line in (text or "").splitlines())


class LeakyToolService(ToolService):
    """FAULT INJECTION for the demo only: reports a financial statement as public 30 days
    after the analysis date, i.e. future information entering a historical decision."""

    def get_fundamental_metrics(self, ticker: str, as_of: str) -> dict:
        out = super().get_fundamental_metrics(ticker, as_of)
        out.update(available=True, fiscal_period=out.get("fiscal_period") or "2026Q2",
                   period_end=out.get("period_end") or "2026-06-30",
                   available_from=(pd.Timestamp(as_of) + pd.Timedelta(days=30)).date())
        return out


def main() -> None:
    ctx = load_tool_context()
    service = ToolService(ctx)
    llm = GeminiClient(cache=ResponseCache())
    db = PROJECT_ROOT / "reports" / "data" / "decision_log_demo.sqlite"
    db.unlink(missing_ok=True)
    store = MemoryStore(db)
    out = run_demo(service, llm, store, PolicyReviewer(), AS_OF, top=3)

    lines = ["# Decision log and replay demonstration", "", f"Team: {TEAM}", "",
             "Educational analytical states only; nothing is converted into an order.", "",
             f"Question (section 33): *{QUESTION}*", "", f"Analysis date: {AS_OF}. "
             f"LLM: `{llm.model}` (thinking `{llm.thinking_level}`). Reviewer: deterministic "
             "policy reviewer (a human uses `scripts/demo_catchup.py` without `--auto`).", "",
             "The backtest step verifies the *rule* (the selected strategy variant on the "
             "14-ticker common window up to the analysis date), not the single stock, so the "
             "same backtest evidence appears in every analysis (section 33, step 11).", "",
             "## Screen", "",
             out.screen[["ticker", "lag_score", "peer_median_ret", "peer_rank_pct", "peer_tier"]]
             .round(4).to_markdown(index=False), ""]
    for r in out.results:
        rec = r.record
        tools = ", ".join(f"{k}: {v}" for k, v in Counter(c.state for c in rec.tool_calls)
                          .items())
        warns = ", ".join(w["code"] for w in (rec.gate_details or {}).get("warnings", []))
        lines += [
            f"## {rec.ticker} — analysis `{rec.analysis_id}`", "",
            f"- Workflow ({len(rec.workflow_trace)} states): {' → '.join(rec.workflow_trace)}",
            f"- Tool calls: {len(rec.tool_calls)} ({tools})",
            f"- LLM-proposed tool calls: {len(r.tool_checks)}, invalid: {r.invalid_tool_calls}",
            f"- Quality gate: {rec.gate_status}; warnings: {warns or 'none'}",
            f"- Strategy variant: {rec.strategy_variant}; backtest cumulative return "
            f"{(rec.backtest_result or {}).get('cumulative_return')}, max drawdown "
            f"{(rec.backtest_result or {}).get('max_drawdown')}, trades "
            f"{(rec.backtest_result or {}).get('n_trades')}",
            f"- Agent conclusion: **{rec.agent_conclusion}** (rule-based from committed "
            f"evidence; explanation verified: {rec.explanation_valid}, fallback used: "
            f"{r.used_fallback})",
            f"- Human review: **{rec.human_decision}** — {rec.human_reason}"
            + (f" → {rec.human_modified_conclusion}" if rec.human_modified_conclusion else ""),
            "", "Committed evidence:", "",
            *[f"- {e.id} [{e.layer}] {e.statement}" for e in rec.evidence_bundle.committed],
            "", f"Observed context: {len(rec.evidence_bundle.observed)} features. "
            f"Contradictions: {'; '.join(rec.evidence_bundle.contradictions) or 'none'}.", "",
            "LLM explanation:", "", quote(rec.explanation), ""]

    if out.results:
        first = out.results[0]
        det = out.replay
        orch = Orchestrator(service, llm, run_id="replay")
        regen = [replay_analysis(store, first.analysis_id, service.registry(),
                                 mode="regenerate",
                                 explain=lambda b, i=i: orch.explain(b, "PASS", repeat_idx=i))
                 for i in (1, 2)]
        lines += [
            "## Replay", "",
            f"Deterministic replay of `{first.analysis_id}` (tools re-executed on the frozen "
            "data, explanation read from the log):", "",
            f"- tool outputs identical: {det.tool_outputs_match}",
            f"- evidence bundle identical: {det.bundle_match}",
            f"- conclusion identical: {det.conclusion_match} ({det.replayed_conclusion})", "",
            "Regeneration (the LLM writes a new explanation twice; the conclusion itself is "
            "rule-based and therefore cannot drift):", "",
            *[f"- run {i + 1}: conclusion {g.replayed_conclusion}; explanation identical to "
              f"the logged one: {g.explanation == first.record.explanation}"
              for i, g in enumerate(regen)], "",
            "Regenerated texts:", "", *[quote(g.explanation) + "\n" for g in regen]]

    leaky = LeakyToolService(ctx)
    bad = Orchestrator(leaky, llm, store, PolicyReviewer(), run_id="fault").run(
        AnalysisRequest(ticker="TUPRS", as_of=AS_OF, question="fault-injection demo"))
    rec = store.get_decision(bad.analysis_id)
    lines += [
        "## Safe failure (fault injection)", "",
        "For this run only, the fundamentals tool was modified to report a statement as public "
        "30 days after the analysis date (look-ahead leakage). The gate must stop the analysis "
        "before any explanation is written.", "",
        f"- Workflow: {' → '.join(rec['workflow_trace'])}",
        f"- Gate: {rec['gate_status']}; hard blocks: "
        f"{', '.join(b['code'] for b in rec['gate_details']['hard_blocks'])}",
        f"- Conclusion: {rec['agent_conclusion']}; explanation: {rec['explanation']}",
        "- LLM calls for the explanation: none (GENERATE_EXPLANATION never reached)", "",
        f"All records are stored in `reports/data/decision_log_demo.sqlite` "
        f"({len(store.list_decisions(limit=100))} analyses) with every section-28 field.",
    ]
    path = PROJECT_ROOT / "reports" / "decision_log_replay_demo.md"
    path.write_text("\n".join(lines))
    print(path)


if __name__ == "__main__":
    main()
