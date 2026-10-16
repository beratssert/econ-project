"""Run harness experiments A-E on the fixed question set.

    python -m bist_harness.experiments.run_experiments --repeats 2 --versions ABCDE

The LLM response cache is off by default so that repeats are independent model calls; the same
model and thinking level are used for every version.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

from bist_harness.agents.specialists import AnalysisRequest
from bist_harness.experiments.metrics import ground_truth, run_metrics, summarize
from bist_harness.experiments.versions import VERSIONS, build_version
from bist_harness.memory.store import MemoryStore
from bist_harness.settings import CONFIG_DIR, PROJECT_ROOT
from bist_harness.tools.service import ToolService

QUESTIONS_FILE = CONFIG_DIR / "experiment_questions.yaml"
OUT_DIR = PROJECT_ROOT / "reports" / "experiments"


def load_questions(path: Path = QUESTIONS_FILE, limit: int | None = None
                   ) -> list[AnalysisRequest]:
    doc = yaml.safe_load(Path(path).read_text())
    reqs = [AnalysisRequest(ticker=r["ticker"], as_of=r["as_of"], question=doc["question"])
            for r in doc["requests"]]
    return reqs[:limit] if limit else reqs


def run_experiments(
    service: ToolService,
    llm,
    requests: list[AnalysisRequest],
    versions: str = "".join(VERSIONS),
    repeats: int = 2,
    sleep_s: float = 0.0,
    store: MemoryStore | None = None,
    log=print,
) -> pd.DataFrame:
    truths = {(r.ticker, r.as_of): ground_truth(service, r) for r in requests}
    built = {v: build_version(v, service, llm, store) for v in versions}
    rows = []
    for req in requests:
        truth = truths[(req.ticker, req.as_of)]
        for v, version in built.items():
            for rep in range(repeats):
                try:
                    out = version.run(req, rep)
                    rows.append(run_metrics(out, truth))
                except Exception as exc:  # a crashed run is a result, not a stop
                    rows.append({"version": v, "ticker": req.ticker, "as_of": req.as_of,
                                 "repeat": rep, "conclusion": None, "error": str(exc)[:300],
                                 "truth_state": truth.state, "unsupported_conclusion": True})
                log(f"{v} {req.ticker} {req.as_of} r{rep}: {rows[-1].get('conclusion')}")
                if sleep_s:
                    time.sleep(sleep_s)
    return pd.DataFrame(rows)


def write_report(runs: pd.DataFrame, out_dir: Path, meta: dict) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "runs.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(out_dir / "summary.csv", index=False)
    lines = [
        "# Harness experiment results",
        "",
        "Team: Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620",
        "",
        f"Model: `{meta.get('model')}` · thinking level: `{meta.get('thinking_level')}` · "
        f"repeats: {meta.get('repeats')} · questions: {meta.get('questions')} · "
        "LLM cache: off",
        "",
        summary.round(3).to_markdown(index=False),
        "",
        "Educational research output; not investment advice.",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines))
    return summary


def main() -> None:  # pragma: no cover - needs API key and frozen data
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default="ABCDE")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    from bist_harness.llm import GeminiClient
    from bist_harness.tools.context import load_tool_context

    llm = GeminiClient(cache=None)
    service = ToolService(load_tool_context())
    reqs = load_questions(limit=args.limit)
    store = MemoryStore(Path(args.out) / "experiment_memory.sqlite")
    runs = run_experiments(service, llm, reqs, args.versions, args.repeats, args.sleep, store)
    summary = write_report(runs, Path(args.out), {
        "model": llm.model, "thinking_level": llm.thinking_level, "repeats": args.repeats,
        "questions": len(reqs)})
    print(summary.round(3).to_string())


if __name__ == "__main__":  # pragma: no cover
    main()
