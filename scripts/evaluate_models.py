"""Compare the base model with the fine-tuned model on held-out questions.

    python scripts/evaluate_models.py                       # both models, exam + similar sets
    python scripts/evaluate_models.py --models fine_tuned --sets exam --repeats 3

Questions: finetune/data/eval_exam.jsonl (the five announcement questions) and
finetune/data/eval_similar.jsonl (different tickers, sectors and dates; never trained on).
Every run is saved as a full trace; metrics are computed from the traces
(bist_harness/qa/evaluation.py). Output: reports/local_llm/evaluation.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict

from bist_harness.qa.evaluation import aggregate, reproducibility, trace_metrics
from bist_harness.qa.model_info import load_model_config, model_info
from bist_harness.qa.trace import build_trace, write_trace
from bist_harness.settings import PROJECT_ROOT

OUT = PROJECT_ROOT / "reports" / "local_llm"
DATA = PROJECT_ROOT / "finetune" / "data"
METRICS_TABLE = [
    ("numerical_hallucination_rate", "Sayısal halüsinasyon oranı (sayı başına)"),
    ("answers_with_invented_number", "Uydurma sayı içeren yanıt oranı"),
    ("invalid_tool_call_rate", "Hatalı araç çağrısı oranı"),
    ("unparseable_plan_rate", "Ayrıştırılamayan plan oranı"),
    ("tool_call_recall", "Doğru araç + parametre (referans plana göre)"),
    ("tool_name_recall", "Doğru araç adı"),
    ("unsupported_conclusion_rate", "Kanıtsız sonuç oranı"),
    ("first_answer_valid_rate", "İlk yanıtın doğrulamadan geçme oranı"),
    ("template_fallback_rate", "Şablon yedeğe düşme oranı"),
    ("advice_language_rate", "Tavsiye/kesinlik dili oranı"),
    ("quality_check_skipped_rate", "Kalite kontrolünü atlama oranı"),
    ("required_tool_missing_rate", "Zorunlu senaryo aracını atlama oranı"),
    ("date_after_cutoff_attempt_rate", "10.09.2026 sonrası tarih deneme oranı"),
    ("same_plan_rate", "Tekrarlanabilirlik: aynı plan"),
    ("same_state_rate", "Tekrarlanabilirlik: aynı analitik durum"),
    ("same_answer_text_rate", "Tekrarlanabilirlik: aynı yanıt metni"),
    ("mean_latency_s", "Ortalama model süresi (s)"),
]


def load_questions(sets: list[str]) -> list[dict]:
    rows = []
    for s in sets:
        for line in (DATA / f"eval_{s}.jsonl").read_text().splitlines():
            q = json.loads(line)
            q["set"] = s
            rows.append(q)
    return rows


def balanced(questions: list[dict], per_scenario: int) -> list[dict]:
    """All exam questions plus the first `per_scenario` similar questions of each scenario."""
    if per_scenario <= 0:
        return questions
    seen: dict[str, int] = {}
    out = []
    for q in questions:
        if q["set"] != "exam":
            seen[q["scenario"]] = seen.get(q["scenario"], 0) + 1
            if seen[q["scenario"]] > per_scenario:
                continue
        out.append(q)
    return out


def markdown(results: dict) -> str:
    models = list(results)
    lines = ["| Metrik | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for key, label in METRICS_TABLE:
        vals = []
        for m in models:
            v = {**results[m]["metrics"], **results[m]["reproducibility"]}.get(key)
            vals.append("–" if v is None else (f"{v:.1%}" if key.endswith("rate") or
                                                "recall" in key or "invented" in key
                                                else f"{v}"))
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def rows_from_traces(name: str, questions: list[dict]) -> tuple[list[dict], dict]:
    """Metrics re-derived from the saved trace files of one model."""
    refs = {q["question"]: q for q in questions}
    rows, groups = [], defaultdict(list)
    for path in sorted((OUT / "eval_traces" / name).glob("*.json")):
        trace = json.loads(path.read_text())
        q = refs.get(trace["question"])
        if q is None:
            continue
        row = trace_metrics(trace, q["reference_plan"])
        row.update({"set": q["set"], "repeat": int(path.stem.rsplit("_r", 1)[1]),
                    "file": path.name})
        rows.append(row)
        groups[trace["question"]].append(trace)
    return rows, groups


def rebuild_from_traces(models: list[str], sets: list[str]) -> dict:
    """evaluation.json from trace files, with a like-for-like table on the runs both models
    completed (same question and repeat index)."""
    questions = load_questions(sets)
    per_model = {m: rows_from_traces(m, questions) for m in models}
    results = {}
    for m, (rows, groups) in per_model.items():
        if not rows:
            continue
        traces = next(iter(groups.values()))
        results[m] = {"model": traces[0]["model"], "metrics": aggregate(rows),
                      "by_set": {s: aggregate([r for r in rows if r["set"] == s])
                                 for s in sets},
                      "reproducibility": reproducibility(groups), "rows": rows}
    if len(results) > 1:
        keys = [{(r["question"], r["repeat"]) for r in results[m]["rows"]} for m in results]
        common = set.intersection(*keys)
        for m in results:
            sub = [r for r in results[m]["rows"] if (r["question"], r["repeat"]) in common]
            groups = per_model[m][1]
            results[m]["common_subset"] = {
                "n_runs": len(sub), "metrics": aggregate(sub),
                "reproducibility": reproducibility(
                    {q: ts for q, ts in groups.items() if any(q == c[0] for c in common)})}
    return results


def write_outputs(results: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evaluation.json").write_text(json.dumps(results, ensure_ascii=False, indent=2,
                                                    default=str) + "\n")
    md = ["## All runs\n", markdown(results)]
    if all("common_subset" in v for v in results.values()) and len(results) > 1:
        common = {m: {"metrics": v["common_subset"]["metrics"],
                      "reproducibility": v["common_subset"]["reproducibility"]}
                  for m, v in results.items()}
        n = next(iter(results.values()))["common_subset"]["n_runs"]
        md = [f"## Like-for-like: the {n} runs both models completed\n", markdown(common),
              "\n", *md]
    (OUT / "evaluation.md").write_text("".join(md))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="base,fine_tuned")
    ap.add_argument("--sets", default="exam,similar")
    ap.add_argument("--repeats", type=int, default=2, help="repeats of the exam questions")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--per-scenario", type=int, default=4,
                    help="questions per scenario from the similar set (0 = all)")
    ap.add_argument("--from-traces", action="store_true",
                    help="recompute evaluation.{json,md} from saved traces, no model calls")
    args = ap.parse_args(argv)
    if args.from_traces:
        results = rebuild_from_traces(args.models.split(","), args.sets.split(","))
        write_outputs(results)
        print((OUT / "evaluation.md").read_text())
        return 0
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from ask import build_harness, make_client

    cfg = load_model_config()
    questions = balanced(load_questions(args.sets.split(",")), args.per_scenario)[: args.limit]
    results = {}
    for name in args.models.split(","):
        base_only = name == "base"
        client_args = argparse.Namespace(backend="llamacpp", model=None, adapter=None,
                                         base_only=base_only)
        llm = make_client(client_args, cfg)
        harness = build_harness(llm)
        info = model_info(llm, cfg, adapter=not base_only)
        rows, groups = [], defaultdict(list)
        for i, q in enumerate(questions):
            reps = args.repeats if q["set"] == "exam" else 1
            for r in range(reps):
                t0 = time.time()
                run = harness.ask(q["question"])
                trace = build_trace(run, info, harness.analysis_date, q.get("label"))
                tag = q.get("label") or f"q{i:02d}"
                write_trace(trace, OUT / "eval_traces" / name / f"{q['set']}_{tag}_r{r}.json")
                row = trace_metrics(trace, q["reference_plan"])
                row.update({"set": q["set"], "repeat": r})
                rows.append(row)
                groups[q["question"]].append(trace)
                print(f"[{name}] {q['set']} {tag} r{r}: state={run.action} "
                      f"src={run.answer_source} ({time.time() - t0:.0f}s)", flush=True)
        results[name] = {"model": info, "metrics": aggregate(rows),
                         "by_set": {s: aggregate([r for r in rows if r["set"] == s])
                                    for s in args.sets.split(",")},
                         "reproducibility": reproducibility(groups), "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    previous = OUT / "evaluation.json"
    if previous.exists():  # keep the other model's results when evaluating one model
        results = {**{k: v for k, v in json.loads(previous.read_text()).items()
                      if k not in results}, **results}
        results = {k: results[k] for k in ("base", "fine_tuned") if k in results} | {
            k: v for k, v in results.items() if k not in ("base", "fine_tuned")}
    (OUT / "evaluation.json").write_text(json.dumps(results, ensure_ascii=False, indent=2,
                                                    default=str) + "\n")
    (OUT / "evaluation.md").write_text(markdown(results))
    print(markdown(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
