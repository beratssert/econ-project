import importlib.util
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent


def load():
    spec = importlib.util.spec_from_file_location("answer_cli", ROOT / "scripts" / "answer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Resp:
    def __init__(self, status=200, data=None):
        self.status_code, self._data = status, data

    def json(self):
        return self._data


def test_split_questions_by_blank_lines_and_comments():
    a = load()
    text = "# sorular\nPGSUS 2025\nen büyük düşüş?\n\n\nKRDMD RSI 80\n# not\n\nTUPRS?\n"
    assert a.split_questions(text) == ["PGSUS 2025 en büyük düşüş?", "KRDMD RSI 80", "TUPRS?"]


def test_loaded_adapter_reports_server_state():
    a = load()

    def down(url, timeout):
        raise requests.ConnectionError

    def up(url, timeout):
        return Resp(200, [{"id": 0, "path": "/x/adapter.gguf", "scale": 1.0}]) \
            if url.endswith("/lora-adapters") else Resp(200)

    assert a.loaded_adapter("http://h:1", get=down) is None
    assert a.loaded_adapter("http://h:1", get=up) == "/x/adapter.gguf"
    assert a.loaded_adapter("http://h:1", get=lambda u, timeout: Resp(503)) is None


def test_refuses_a_server_with_another_adapter(monkeypatch, tmp_path):
    a = load()
    monkeypatch.setenv("BIST_ADAPTER", "v1")  # main sets it; monkeypatch restores it
    monkeypatch.setattr(a, "loaded_adapter", lambda host: "/elsewhere/adapter.gguf")
    with pytest.raises(SystemExit, match="another adapter"):
        a.main(["--adapter", "v1", "--out", str(tmp_path), "soru?"])


def test_wait_ready_stops_when_the_server_exits():
    a = load()

    class Dead:
        returncode = 1

        def poll(self):
            return 1

    with pytest.raises(SystemExit, match="exited with code 1"):
        a.wait_ready("http://h:1", Dead(), timeout=5)


def test_writes_one_json_with_every_answer_and_its_trace(monkeypatch, tmp_path):
    import json
    import sys
    import types

    a = load()
    monkeypatch.setenv("BIST_ADAPTER", "v2")
    gguf = str(ROOT / "finetune" / "adapter_v2" / "adapter.gguf")
    monkeypatch.setattr(a, "loaded_adapter", lambda host: gguf)  # server already up

    def ask_once(harness, llm, q, label, base_only, cfg):
        return {"trace_id": label, "question": q, "analysis_date": "2026-09-10",
                "model": {"name": "bist-qa"}, "final_answer": f"cevap: {q}",
                "analytical_state": "WATCH", "answer_source": "model"}

    fake = types.SimpleNamespace(ask_once=ask_once, build_harness=lambda llm: None,
                                 make_client=lambda args, cfg: None)
    monkeypatch.setitem(sys.modules, "ask", fake)
    monkeypatch.setattr("bist_harness.qa.trace.write_trace",
                        lambda t, p: Path(p).write_text(json.dumps(t)))
    out = tmp_path / "desk" / "cevaplar.json"
    qfile = tmp_path / "q.txt"
    qfile.write_text("soru bir\n\nsoru iki\n", encoding="utf-8")
    assert a.main(["--file", str(qfile), "--out", str(tmp_path / "run"),
                   "--json", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["adapter"] == "v2" and data["prompt_version"] == "qa-v2"
    assert data["n_questions"] == 2 and data["analysis_date"] == "2026-09-10"
    first = data["answers"][0]
    assert (first["id"], first["question"], first["answer"]) == ("Q01", "soru bir",
                                                                 "cevap: soru bir")
    assert first["trace"]["trace_id"] == "Q01" and first["trace_file"].endswith("Q01.json")
    assert (tmp_path / "run" / "answers.md").exists()
