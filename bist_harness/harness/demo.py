"""End-to-end harness scenario (assignment section 33).

User question: "Find BIST 100 stocks that are lagging a strong sector but may be entering a
historically favorable catch-up state."
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from bist_harness.agents.orchestrator import AnalysisResult, Orchestrator
from bist_harness.agents.specialists import AnalysisRequest
from bist_harness.memory.decision_log import ReplayReport, replay_analysis
from bist_harness.memory.store import MemoryStore
from bist_harness.tools.service import ToolError, ToolService

QUESTION = ("Find BIST 100 stocks that are lagging a strong sector but may be entering a "
            "historically favorable catch-up state.")


def screen_laggards(service: ToolService, as_of: str, window: int = 20,
                    require_strong_sector: bool = True) -> pd.DataFrame:
    """Rank every universe stock against its peers and keep laggards of strong sectors."""
    rows = []
    for t in service.ds.universe_tickers:
        if t not in service.ds.prices:
            continue
        try:
            rows.append(service.call("rank_sector_relative_strength", ticker=t, as_of=as_of,
                                     window=window))
        except ToolError:
            continue
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    strong = df["peer_median_ret"].fillna(-1) > 0 if require_strong_sector else True
    lag = df["label"] == "laggard"
    return df[strong & lag & ~df["includes_self"]].sort_values("lag_score").reset_index(drop=True)


@dataclass
class DemoOutput:
    screen: pd.DataFrame
    results: list[AnalysisResult]
    replay: ReplayReport | None


def run_demo(service: ToolService, llm, store: MemoryStore, reviewer, as_of: str,
             top: int = 3, require_strong_sector: bool = True) -> DemoOutput:
    screen = screen_laggards(service, as_of, require_strong_sector=require_strong_sector)
    orch = Orchestrator(service, llm, store, reviewer, run_id="demo")
    results = [orch.run(AnalysisRequest(ticker=t, as_of=as_of, question=QUESTION))
               for t in screen["ticker"].head(top)]
    replay = None
    if results:
        replay = replay_analysis(store, results[0].analysis_id, service.registry())
    return DemoOutput(screen, results, replay)
