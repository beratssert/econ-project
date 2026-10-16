"""Classroom demo of the section-33 scenario on the frozen dataset.

    python scripts/demo_catchup.py --as-of 2026-10-16 --top 3          # interactive review
    python scripts/demo_catchup.py --auto --no-llm                     # offline, policy review
"""

from __future__ import annotations

import argparse

from bist_harness.harness.demo import QUESTION, run_demo
from bist_harness.harness.human_review import CLIReviewer, PolicyReviewer
from bist_harness.memory.store import MemoryStore
from bist_harness.settings import DATA_FREEZE_DATE
from bist_harness.tools.context import load_tool_context
from bist_harness.tools.service import ToolService


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=DATA_FREEZE_DATE.isoformat())
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--auto", action="store_true", help="use the deterministic policy reviewer")
    ap.add_argument("--no-llm", action="store_true", help="template explanations only")
    ap.add_argument("--include-weak", action="store_true",
                    help="also analyze laggards whose peer group is not strong")
    args = ap.parse_args()

    llm = None
    if not args.no_llm:
        from bist_harness.llm import GeminiClient, ResponseCache

        llm = GeminiClient(cache=ResponseCache())
    reviewer = PolicyReviewer() if args.auto else CLIReviewer(name="classroom")
    service = ToolService(load_tool_context())
    store = MemoryStore()
    print(f"Question: {QUESTION}\nAnalysis date: {args.as_of}\n")
    out = run_demo(service, llm, store, reviewer, args.as_of, args.top,
                   require_strong_sector=not args.include_weak)
    if out.screen.empty:
        print("No laggards of strong peer groups at this date: the harness proposes no "
              "catch-up candidate. Try another --as-of or --include-weak.")
        return
    print("Screen (laggards of strong peer groups):")
    print(out.screen[["ticker", "lag_score", "peer_median_ret", "peer_tier"]].to_string())
    for r in out.results:
        rec = r.record
        print(f"\n{rec.ticker}: {rec.agent_conclusion} | gate {rec.gate_status} | human "
              f"{rec.human_decision} ({rec.human_reason}) | trace {len(r.trace)} states")
    if out.replay:
        print(f"\nReplay {out.replay.analysis_id}: tools match={out.replay.tool_outputs_match}, "
              f"bundle match={out.replay.bundle_match}, "
              f"conclusion match={out.replay.conclusion_match}")


if __name__ == "__main__":
    main()
