import hashlib
import importlib.util
import json
import socket
from pathlib import Path

from conftest import make_tool_context
from test_qa_harness import GOOD, _gap_pct, scripted

from bist_harness.cutoff import cut_context
from bist_harness.qa.harness import QAHarness
from bist_harness.qa.model_info import model_info, sha256_file
from bist_harness.qa.trace import validate_trace
from bist_harness.tools.service import ToolService

ROOT = Path(__file__).resolve().parent.parent
CUT = "2026-09-10"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_llm():
    def answer(user, last, n):
        return (f"Fark %{_gap_pct(user)} [E1]. Bu çıktı yatırım tavsiyesi değildir; geçmiş "
                "veriler gelecekteki getiriyi garanti etmez.\nAnalitik durum: INVESTIGATE")
    llm = scripted(GOOD, answer)
    llm.temperature, llm.seed = 0.0, 481
    return llm


def test_ask_cli_writes_valid_trace(tmp_path, monkeypatch, capsys):
    ask = load_script("ask")
    llm = fake_llm()
    monkeypatch.setattr(ask, "make_client", lambda args, cfg: llm)
    monkeypatch.setattr(ask, "build_harness", lambda llm, use_rag=True: QAHarness(
        ToolService(cut_context(make_tool_context(), CUT)), llm, CUT))
    out = tmp_path / "t.json"
    assert ask.main(["Bankalarda geride kalan hangisi?", "--label", "S1", "--out",
                     str(out)]) == 0
    trace = json.loads(out.read_text())
    assert validate_trace(trace) == [] and trace["scenario"] == "S1"
    assert trace["model"]["base_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert "Analitik durum: INVESTIGATE" in capsys.readouterr().out


def test_model_info_hashes_adapter(tmp_path):
    f = tmp_path / "adapter_model.safetensors"
    f.write_bytes(b"lora")
    assert sha256_file(f) == hashlib.sha256(b"lora").hexdigest()
    assert sha256_file(tmp_path / "missing") is None
    cfg = {"base_model": {"name": "b", "source": "s"}, "adapter": {"path": str(f)}}
    info = model_info(fake_llm(), cfg)
    assert info["adapter_sha256"] == sha256_file(f) and info["fine_tuned"]
    assert model_info(fake_llm(), cfg, adapter=False)["adapter_sha256"] is None


def test_question_answering_makes_no_network_calls(monkeypatch):
    """Offline guarantee: a full run opens no socket to anywhere but localhost."""
    attempts = []
    real = socket.socket.connect

    def guarded(self, address):
        attempts.append(address)
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"network access attempted: {address}")
        return real(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    run = QAHarness(ToolService(cut_context(make_tool_context(), CUT)), fake_llm(), CUT).ask(
        "Bankalarda geride kalan hangisi?")
    assert run.answer_source == "model" and attempts == []


def test_no_cloud_client_on_the_question_answering_path():
    paths = list((ROOT / "bist_harness" / "qa").glob("*.py")) + [
        ROOT / "bist_harness" / "llm" / "local.py", ROOT / "bist_harness" / "rag" /
        "retriever.py", ROOT / "scripts" / "ask.py"]
    for p in paths:
        text = p.read_text()
        for banned in ("GeminiClient", "google.genai", "openai", "anthropic", "load_llm_config"):
            assert banned not in text, (p.name, banned)


def test_run_traces_writes_valid_scenario_files(tmp_path, monkeypatch):
    import sys

    from bist_harness.finetune import exam

    sys.path.insert(0, str(ROOT / "scripts"))
    rt = load_script("run_traces")
    ask = sys.modules.get("ask") or load_script("ask")
    sys.modules["ask"] = ask
    llm = fake_llm()
    monkeypatch.setattr(ask, "make_client", lambda args, cfg: llm)
    monkeypatch.setattr(ask, "build_harness", lambda llm, use_rag=True: QAHarness(
        ToolService(cut_context(make_tool_context(), CUT)), llm, CUT))
    monkeypatch.setattr(rt, "OUT", tmp_path)
    item = exam.EXAM[0]
    monkeypatch.setattr(rt, "EXAM", [type(item)(item.scenario, "Bankalarda geride kalan?",
                                                item.calls, {"label": "S1"})])
    assert rt.main(["--repeats", "2"]) == 0
    trace = json.loads((tmp_path / "scenario_S1.json").read_text())
    assert validate_trace(trace) == []
    assert trace["repeat_check"]["n_runs"] == 2 and trace["repeat_check"]["same_state"]
    assert (tmp_path / "repeats" / "scenario_S1_run2.json").exists()
    assert json.loads((tmp_path / "all_traces.json").read_text())["traces"][0]["scenario"] == "S1"
