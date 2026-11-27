"""Ask the local fine-tuned model a question; print the answer and save the full trace.

    python scripts/ask.py "THYAO'da ... örüntü var mı?"
    python scripts/ask.py --question-file q.txt --label S2 --out traces/live.json
    python scripts/ask.py --base-only "..."          # same server, adapter switched off
    python scripts/ask.py --backend hf --adapter finetune/adapter "..."

Runs fully offline: llama.cpp on localhost with the LoRA adapter applied at run time (default;
start it with scripts/serve_local_model.py), or Hugging Face + PEFT from the local cache.
The same code path is used for the prepared traces and for a live question.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from bist_harness.qa.harness import QAHarness
from bist_harness.qa.model_info import load_model_config, model_info
from bist_harness.qa.trace import build_trace, write_trace
from bist_harness.rag.retriever import Retriever
from bist_harness.settings import PROJECT_ROOT, analysis_date


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def make_client(args, cfg: dict):
    gen = cfg["generation"]
    if args.backend == "hf":
        from bist_harness.llm.local import HFAdapterClient

        adapter = None if args.base_only else (args.adapter or str(
            PROJECT_ROOT / Path(cfg["adapter"]["path"]).parent))
        return HFAdapterClient(cfg["base_model"]["name"], adapter, seed=gen["seed"])
    if args.backend == "ollama":
        from bist_harness.llm.local import OllamaClient

        return OllamaClient(args.model or cfg["ollama"]["base_only_model"],
                            host=cfg["ollama"]["host"], temperature=gen["temperature"],
                            seed=gen["seed"], num_ctx=gen["num_ctx"])
    from bist_harness.llm.local import LlamaCppClient

    lc = cfg["llamacpp"]
    return LlamaCppClient(f"{cfg['base_model']['name']} (Q4_K_M)" if args.base_only
                          else lc["model"], host=lc["host"],
                          lora_scale=0.0 if args.base_only else 1.0,
                          temperature=gen["temperature"], seed=gen["seed"])


def build_harness(llm, use_rag: bool = True):
    from bist_harness.tools.context import load_qa_context
    from bist_harness.tools.service import ToolService

    log("loading data cut at the analysis date")
    service = ToolService(load_qa_context())
    return QAHarness(service, llm, analysis_date().isoformat(),
                     retriever=Retriever.load() if use_rag else None)


def ask_once(harness, llm, question: str, label: str | None, base_only: bool,
             cfg: dict) -> dict:
    log("planning, running tools and answering (this can take a few minutes)")
    run = harness.ask(question)
    log(f"done: state={run.action} source={run.answer_source} tools={len(run.tool_calls)}")
    return build_trace(run, model_info(llm, cfg, adapter=not base_only),
                       harness.analysis_date, label)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--question-file")
    ap.add_argument("--label", help="scenario label stored in the trace (e.g. S1)")
    ap.add_argument("--backend", choices=("llamacpp", "ollama", "hf"), default="llamacpp")
    ap.add_argument("--model", help="Ollama model name (--backend ollama, base model only)")
    ap.add_argument("--adapter", help="adapter directory for --backend hf")
    ap.add_argument("--base-only", action="store_true", help="run the base model, no adapter")
    ap.add_argument("--no-rag", action="store_true")
    ap.add_argument("--out", help="trace path (default traces/live/<trace_id>.json)")
    args = ap.parse_args(argv)
    question = args.question or (Path(args.question_file).read_text().strip()
                                 if args.question_file else None)
    if not question:
        ap.error("give a question or --question-file")
    cfg = load_model_config()
    llm = make_client(args, cfg)
    harness = build_harness(llm, use_rag=not args.no_rag)
    trace = ask_once(harness, llm, question, args.label, args.base_only, cfg)
    out = Path(args.out) if args.out else PROJECT_ROOT / "traces" / "live" / \
        f"{trace['trace_id']}.json"
    write_trace(trace, out)
    print(trace["final_answer"])
    log(f"trace saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
