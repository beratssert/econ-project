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
