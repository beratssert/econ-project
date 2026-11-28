"""submission.json: one manifest for code, fine-tuning files, adapter, RAG and traces.

`build_manifest` describes what is in the repository (paths, SHA-256 hashes, counts,
hyperparameters); `verify_manifest` re-checks every hash, the traces and the offline rule.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from bist_harness.qa.model_info import load_model_config, sha256_file
from bist_harness.qa.trace import validate_trace

LABELS = ("S1", "S2", "S3", "S4", "S5")
CODE = {
    "tools": ["bist_harness/tools/service.py", "bist_harness/tools/context.py",
              "bist_harness/mcp_server/server.py", "bist_harness/research/qa_studies.py",
              "bist_harness/cutoff.py"],
    "harness": ["bist_harness/qa/harness.py", "bist_harness/qa/guard.py",
                "bist_harness/qa/rules.py", "bist_harness/qa/prompts.py",
                "bist_harness/qa/schemas.py", "bist_harness/qa/compact.py",
                "bist_harness/qa/trace.py", "bist_harness/harness/states.py",
                "bist_harness/evidence/citation.py", "bist_harness/llm/local.py",
                "bist_harness/rag/retriever.py", "bist_harness/rag/knowledge.py"],
    "scripts": ["scripts/ask.py", "scripts/run_traces.py", "scripts/evaluate_models.py",
                "scripts/build_finetune_data.py", "scripts/build_rag.py",
                "scripts/serve_local_model.py", "scripts/make_training_bundle.py",
                "scripts/build_submission.py", "scripts/verify_submission.py",
                "finetune/train_qlora.py", "finetune/train_qlora.ipynb"],
    "package": ["bist_harness", "requirements.txt", "requirements-local.txt",
                "requirements-experiments.txt",
                "pyproject.toml"],
}
CLOUD_MARKERS = ("GeminiClient", "google.genai", "import openai", "import anthropic",
                 "api.openai.com", "generativelanguage.googleapis.com")


def _file(root: Path, rel: str) -> dict:
    p = root / rel
    return {"path": rel, "exists": p.exists(),
            "sha256": sha256_file(p) if p.is_file() else None,
            "size_bytes": p.stat().st_size if p.is_file() else None}


def _jsonl_count(path: Path) -> int | None:
    return sum(1 for line in path.read_text().splitlines() if line.strip()) \
        if path.exists() else None


def build_manifest(root: Path, team: list[dict] | None = None) -> dict:
    cfg = load_model_config(root / "config" / "local_model.yaml")
    ft = json.loads((root / "finetune" / "config.json").read_text())
    adapter_rel = cfg["adapter"]["path"]
    log_path = root / Path(adapter_rel).parent / "training_log.json"
    rag_path = root / "rag" / "knowledge_base.json"
    rag = json.loads(rag_path.read_text()) if rag_path.exists() else {}
    traces = []
    for label in LABELS:
        rel = f"traces/scenario_{label}.json"
        entry = _file(root, rel)
        if entry["exists"]:
            t = json.loads((root / rel).read_text())
            entry.update({"label": label, "question": t["question"],
                          "analytical_state": t["analytical_state"],
                          "answer_source": t["answer_source"],
                          "model": t["model"].get("name"),
                          "adapter_sha256": t["model"].get("adapter_sha256"),
                          "repeat_check": t.get("repeat_check")})
        else:
            entry["label"] = label
        traces.append(entry)
    return {
        "manifest_version": "submission-v1",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "project": "Integrated BIST 100 Agentic Financial Analytics Harness — local LLM",
        "course": "CSE-481 Engineering Economics, Akdeniz University, 2026",
        "team": team or [],
        "analysis_date": "2026-09-10", "data_period": ["2024-01-01", "2026-09-10"],
        "base_model": {**cfg["base_model"],
                       "training_checkpoint": ft.get("training_checkpoint")},
        "adapter": {**_file(root, adapter_rel), "format": cfg["adapter"]["format"],
                    "config": _file(root, cfg["adapter"]["config"])},
        "fine_tuning": {
            "config": _file(root, "finetune/config.json"),
            "method": ft["method"], "lora": ft["lora"], "hyperparameters": ft["training"],
            "train_data": {**_file(root, "finetune/data/train.jsonl"),
                           "records": _jsonl_count(root / "finetune/data/train.jsonl")},
            "dev_data": {**_file(root, "finetune/data/dev.jsonl"),
                         "records": _jsonl_count(root / "finetune/data/dev.jsonl")},
            "data_card": _file(root, "finetune/data/data_card.json"),
            "eval_questions": [_file(root, "finetune/data/eval_exam.jsonl"),
                               _file(root, "finetune/data/eval_similar.jsonl")],
            "training_log": _file(root, str(log_path.relative_to(root))),
        },
        "rag": {**_file(root, "rag/knowledge_base.json"), "version": rag.get("version"),
                "documents": len(rag.get("documents", [])), "retrieval": rag.get("retrieval")},
        "traces": traces,
        "all_traces": _file(root, "traces/all_traces.json"),
        "evaluation": _file(root, "reports/local_llm/evaluation.json"),
        "code": {k: [_file(root, p) for p in v] for k, v in CODE.items()},
        "runtime": {"backend": "llama.cpp llama-server on localhost: base GGUF + LoRA adapter "
                               "(GGUF conversion of the delivered safetensors) applied at run "
                               "time; optional transformers+peft from the local cache",
                    "server": cfg["llamacpp"]["host"],
                    "base_gguf": cfg["llamacpp"]["base_gguf"],
                    "base_gguf_sha256": cfg["llamacpp"].get("base_gguf_sha256"),
                    "adapter_gguf": _file(root, cfg["adapter"]["gguf"]),
                    "generation": cfg["generation"], "offline": True,
                    "cloud_api_calls": "none on the question-answering path",
                    "response_cache": False},
        "how_to_run": [
            "brew install ollama llama.cpp && ollama pull " + cfg["ollama"]["base_only_model"],
            "unzip the adapter into finetune/adapter/ (adapter_model.safetensors)",
            "python scripts/serve_local_model.py   # converts the adapter, starts llama-server",
            "python scripts/ask.py \"<soru>\"",
            "python scripts/run_traces.py",
            "python scripts/verify_submission.py",
        ],
    }


def verify_manifest(manifest: dict, root: Path) -> list[str]:
    """Problems found (empty list = the submission is complete and consistent)."""
    errors: list[str] = []

    def check(entry: dict, what: str, required: bool = True):
        p = root / entry["path"]
        if not p.exists():
            if required:
                errors.append(f"{what}: missing {entry['path']}")
            return
        if p.is_file() and entry.get("sha256") and sha256_file(p) != entry["sha256"]:
            errors.append(f"{what}: sha256 mismatch for {entry['path']}")

    check(manifest["adapter"], "adapter")
    check(manifest["adapter"]["config"], "adapter config")
    ft = manifest["fine_tuning"]
    for key in ("config", "train_data", "dev_data", "data_card"):
        check(ft[key], key)
    check(ft["training_log"], "training log")
    check(manifest["rag"], "rag")
    for group, entries in manifest["code"].items():
        for e in entries:
            check(e, f"code/{group}")
    adapter_sha = manifest["adapter"].get("sha256")
    for t in manifest["traces"]:
        check(t, f"trace {t['label']}")
        p = root / t["path"]
        if not p.exists():
            continue
        trace = json.loads(p.read_text())
        errs = validate_trace(trace)
        if errs:
            errors.append(f"trace {t['label']}: {errs}")
        if trace["model"].get("adapter_sha256") != adapter_sha:
            errors.append(f"trace {t['label']}: produced with a different adapter")
        if trace.get("answer_source") != "model":
            errors.append(f"trace {t['label']}: answer not produced by the model "
                          f"({trace.get('answer_source')})")
    for rel in [e["path"] for e in manifest["code"]["harness"] + manifest["code"]["tools"]] + \
            ["scripts/ask.py", "scripts/run_traces.py"]:
        text = (root / rel).read_text() if (root / rel).is_file() else ""
        for marker in CLOUD_MARKERS:
            if marker in text:
                errors.append(f"cloud reference {marker!r} in {rel}")
    return errors
