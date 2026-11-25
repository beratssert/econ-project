import json
import shutil
from pathlib import Path

import pytest
from conftest import make_tool_context
from test_ask_cli import fake_llm
from test_qa_harness import CUT

from bist_harness.cutoff import cut_context
from bist_harness.qa.harness import QAHarness
from bist_harness.qa.trace import build_trace, write_trace
from bist_harness.submission import CODE, build_manifest, verify_manifest
from bist_harness.tools.service import ToolService

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def repo(tmp_path):
    """A copy of the delivered layout with a fake adapter and five traces."""
    for rel in ["config/local_model.yaml", "finetune/config.json", "rag/knowledge_base.json",
                "finetune/data/train.jsonl", "finetune/data/dev.jsonl",
                "finetune/data/data_card.json", "finetune/data/eval_exam.jsonl",
                "finetune/data/eval_similar.jsonl"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    for group in CODE.values():
        for rel in group:
            src = ROOT / rel
            if src.is_dir():
                continue
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, tmp_path / rel)
    (tmp_path / "bist_harness").mkdir(exist_ok=True)
    ad = tmp_path / "finetune/adapter"
    ad.mkdir(parents=True)
    (ad / "adapter_model.safetensors").write_bytes(b"lora-weights")
    (ad / "adapter_config.json").write_text("{}")
    (ad / "training_log.json").write_text("{}")
    from bist_harness.qa.model_info import sha256_file

    sha = sha256_file(ad / "adapter_model.safetensors")
    svc = ToolService(cut_context(make_tool_context(), CUT))
    for label in ("S1", "S2", "S3", "S4", "S5"):
        run = QAHarness(svc, fake_llm(), CUT).ask("Bankalarda geride kalan?")
        model = {"name": "bist-qa", "base_model": "Qwen/Qwen2.5-7B-Instruct",
                 "adapter_sha256": sha, "backend": "ollama"}
        write_trace(build_trace(run, model, CUT, label),
                    tmp_path / "traces" / f"scenario_{label}.json")
    return tmp_path


def test_manifest_lists_everything_and_verifies(repo):
    m = build_manifest(repo, [{"name": "x"}])
    assert m["base_model"]["name"] == "Qwen/Qwen2.5-7B-Instruct"
    assert m["adapter"]["sha256"] and m["adapter"]["format"].startswith("safetensors")
    assert m["fine_tuning"]["train_data"]["records"] > 0 and m["rag"]["documents"] > 30
    assert [t["label"] for t in m["traces"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert verify_manifest(m, repo) == []
    json.dumps(m)  # serialisable


def test_verify_detects_tampering(repo):
    m = build_manifest(repo)
    (repo / "finetune/adapter/adapter_model.safetensors").write_bytes(b"other")
    errs = verify_manifest(m, repo)
    assert any("adapter: sha256 mismatch" in e for e in errs)
    m2 = build_manifest(repo)
    assert any("different adapter" in e for e in verify_manifest(m2, repo))
    (repo / "traces/scenario_S3.json").unlink()
    assert any("trace S3: missing" in e for e in verify_manifest(build_manifest(repo), repo))


def test_verify_flags_cloud_code(repo):
    p = repo / "bist_harness/qa/harness.py"
    p.write_text(p.read_text() + "\nfrom google.genai import Client\n")
    assert any("cloud reference" in e for e in verify_manifest(build_manifest(repo), repo))
