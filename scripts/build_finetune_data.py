"""Build the fine-tuning dataset (JSONL chat records) from the teacher harness.

    python scripts/build_finetune_data.py            # full dataset
    python scripts/build_finetune_data.py --small    # quick smoke build

Writes finetune/data/{train,dev}.jsonl (chat records: system, user, assistant),
finetune/data/{eval_similar,eval_exam}.jsonl (questions + reference plans, no answers) and
finetune/data/data_card.json (counts, lengths, seeds, exclusions, method).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from bist_harness.finetune.exam import EXAM
from bist_harness.finetune.questions import EXAM_KEYS, generate
from bist_harness.finetune.questions_v2 import INSTRUCTOR_KEYS, generate_v2
from bist_harness.finetune.teacher import TeacherError, TeacherHarness, to_records
from bist_harness.qa.prompts import prompt_version
from bist_harness.rag.knowledge import KB_VERSION
from bist_harness.rag.retriever import Retriever
from bist_harness.settings import PROJECT_ROOT, analysis_date

OUT = PROJECT_ROOT / "finetune" / "data"
TRAIN = {"catch_up": 200, "weekday_pattern": 160, "technical_reversal": 200,
         "fundamental_reaction": 140, "macro_advice": 110, "macro": 70}
TRAIN_V2 = {"period_stats": 150, "condition_scan": 210, "rule_backtest": 120, "squeeze": 60,
            "divergence": 60, "earnings_momentum": 60}
INSTRUCTOR_QUESTIONS = OUT.parent / "data" / "instructor_questions.json"
SEEDS = {"train": 1, "dev": 2, "eval_similar": 3}


def teach_all(teacher, items, split, log_every=100):
    records, failures, meta = [], [], Counter()
    t0 = time.time()
    for i, it in enumerate(items, 1):
        try:
            run = teacher.teach(it, seed=i)
        except TeacherError as exc:
            failures.append({"question": it.question, "error": str(exc)[:300]})
            continue
        for r in to_records(run):
            r.update({"scenario": it.scenario, "split": split, "action": run.action})
            records.append(r)
        meta[it.scenario] += 1
        meta[f"action:{run.action}"] += 1
        if i % log_every == 0:
            print(f"  {split}: {i}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    return records, failures, meta


def write_jsonl(path: Path, rows) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def lengths(records) -> dict:
    chars = sorted(sum(len(m["content"]) for m in r["messages"]) for r in records)
    if not chars:
        return {}
    return {"max_chars": chars[-1], "median_chars": chars[len(chars) // 2],
            "p95_chars": chars[int(len(chars) * 0.95)],
            "approx_max_tokens": chars[-1] // 3}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true")
    args = ap.parse_args(argv)
    if prompt_version() != "qa-v2":
        raise SystemExit("build the qa-v2 dataset with BIST_PROMPT_VERSION=qa-v2")
    scale = 0.05 if args.small else 1.0
    train_counts = {k: max(2, int(v * scale)) for k, v in TRAIN.items()}
    dev_counts = {k: max(1, v // 10) for k, v in train_counts.items()}
    sim_counts = {k: max(1, v // 25) for k, v in train_counts.items()}
    train_v2 = {k: max(2, int(v * scale)) for k, v in TRAIN_V2.items()}
    dev_v2 = {k: max(1, v // 10) for k, v in train_v2.items()}
    sim_v2 = {k: max(1, v // 15) for k, v in train_v2.items()}

    from bist_harness.tools.context import load_qa_context
    from bist_harness.tools.service import ToolService

    teacher = TeacherHarness(ToolService(load_qa_context()), object(),
                             analysis_date().isoformat(), retriever=Retriever.load())
    train_items = generate(train_counts, SEEDS["train"])
    train_items += generate_v2(train_v2, SEEDS["train"])
    used = {i.key for i in train_items}
    dev_items = generate(dev_counts, SEEDS["dev"], exclude=used)
    dev_items += generate_v2(dev_v2, SEEDS["dev"], exclude=used)
    used |= {i.key for i in dev_items}
    sim_items = generate(sim_counts, SEEDS["eval_similar"], exclude=used)
    sim_items += generate_v2(sim_v2, SEEDS["eval_similar"], exclude=used)

    OUT.mkdir(parents=True, exist_ok=True)
    card = {"prompt_version": prompt_version(), "knowledge_base": KB_VERSION,
            "analysis_date": analysis_date().isoformat(), "seeds": SEEDS,
            "generator_counts": {**train_counts, **train_v2},
            "method": "Questions from Turkish templates with sampled tickers, sectors, dates, "
                      "windows, patterns, events and conditions. The gold plan is run by the "
                      "real harness on data cut at the analysis date; the target answer is "
                      "written by deterministic templates from the compact tool outputs and "
                      "must pass the same numeric/citation/advice/state verifier as a model "
                      "answer. One chat record per model call (plan, answer). No cloud model.",
            "exclusions": "the five announcement questions' parameter combinations "
                          f"({len(EXAM_KEYS)}) and the instructor-style questions of other "
                          f"groups ({len(INSTRUCTOR_KEYS)} parameter combinations) are "
                          "excluded from train/dev/eval_similar; "
                          "dev and eval_similar exclude every train combination"}
    for split, items in (("train", train_items), ("dev", dev_items)):
        print(f"{split}: {len(items)} questions", flush=True)
        recs, fails, meta = teach_all(teacher, items, split)
        write_jsonl(OUT / f"{split}.jsonl", recs)
        card[split] = {"questions": len(items), "records": len(recs),
                       "teacher_failures": len(fails), "failures": fails[:10],
                       "by_scenario": {k: v for k, v in meta.items()
                                       if not k.startswith("action:")},
                       "by_action": {k[7:]: v for k, v in meta.items()
                                     if k.startswith("action:")},
                       "by_purpose": dict(Counter(r["purpose"] for r in recs)),
                       "lengths": lengths(recs)}
    for split, items in (("eval_similar", sim_items), ("eval_exam", EXAM)):
        write_jsonl(OUT / f"{split}.jsonl", [
            {"label": i.meta.get("label"), "scenario": i.scenario, "question": i.question,
             "reference_plan": i.plan(), "meta": {k: v for k, v in i.meta.items()
                                                  if k != "key"}} for i in items])
        card[split] = {"questions": len(items)}
    if INSTRUCTOR_QUESTIONS.exists():
        qs = json.loads(INSTRUCTOR_QUESTIONS.read_text())
        write_jsonl(OUT / "eval_instructor.jsonl", [{"label": f"Q{k:02d}", "question": q}
                                                    for k, q in enumerate(qs)])
        card["eval_instructor"] = {"questions": len(qs)}
    (OUT / "data_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: card[k] for k in ("train", "dev")}, ensure_ascii=False)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
