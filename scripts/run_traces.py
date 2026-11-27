"""Run the five announcement questions with the delivered model and save their full traces.

    python scripts/run_traces.py                 # fine-tuned model, each question twice
    python scripts/run_traces.py --repeats 1 --only S1,S5

Writes traces/scenario_<S>.json (first run; includes the repeat's comparison) and
traces/all_traces.json. Same code path as scripts/ask.py; the model is asked the question text
verbatim and no answer is stored or reused (the response cache does not exist for local models).
"""

from __future__ import annotations

import argparse
import json
import sys

from bist_harness.finetune.exam import EXAM
from bist_harness.qa.model_info import load_model_config, model_info
from bist_harness.qa.trace import build_trace, validate_trace, write_trace
from bist_harness.settings import PROJECT_ROOT

OUT = PROJECT_ROOT / "traces"


def repeat_summary(traces: list[dict]) -> dict:
    first = traces[0]
    return {"n_runs": len(traces),
            "same_plan": len({json.dumps(t["plan"], sort_keys=True) for t in traces}) == 1,
            "same_state": len({t["analytical_state"] for t in traces}) == 1,
            "same_answer_text": len({t["final_answer"] for t in traces}) == 1,
            "trace_ids": [t["trace_id"] for t in traces],
            "states": [t["analytical_state"] for t in traces],
            "first_trace_id": first["trace_id"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--only", help="comma-separated labels, e.g. S1,S3")
    ap.add_argument("--base-only", action="store_true")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from ask import build_harness, log, make_client

    cfg = load_model_config()
    llm = make_client(argparse.Namespace(backend="llamacpp", model=None, adapter=None,
                                         base_only=args.base_only), cfg)
    harness = build_harness(llm)
    info = model_info(llm, cfg, adapter=not args.base_only)
    wanted = set(args.only.split(",")) if args.only else None
    collected = []
    for item in EXAM:
        label = item.meta["label"]
        if wanted and label not in wanted:
            continue
        runs = []
        for r in range(args.repeats):
            log(f"{label} run {r + 1}/{args.repeats}")
            runs.append(build_trace(harness.ask(item.question), info, harness.analysis_date,
                                    label))
        trace = dict(runs[0])
        trace["repeat_check"] = repeat_summary(runs)
        errors = validate_trace(trace)
        if errors:
            raise SystemExit(f"{label}: invalid trace {errors}")
        write_trace(trace, OUT / f"scenario_{label}.json")
        for k, extra in enumerate(runs[1:], 2):
            write_trace(extra, OUT / "repeats" / f"scenario_{label}_run{k}.json")
        collected.append(trace)
        log(f"{label}: state={trace['analytical_state']} source={trace['answer_source']} "
            f"repeat={trace['repeat_check']}")
    write_trace({"model": info, "analysis_date": harness.analysis_date,
                 "traces": collected}, OUT / "all_traces.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
