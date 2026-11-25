import pytest
import requests

from bist_harness.llm.client import Message
from bist_harness.llm.local import LocalModelError, OllamaClient, assert_local, to_chat_messages


class FakeResp:
    def __init__(self, data, status=200):
        self.data, self.status = data, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status}")

    def json(self):
        return self.data


def test_only_local_hosts_are_allowed():
    assert assert_local("http://127.0.0.1:11434")
    assert assert_local("http://localhost:11434")
    for url in ("https://api.openai.com", "http://10.0.0.5:11434", "https://ollama.com"):
        with pytest.raises(LocalModelError, match="non-local"):
            OllamaClient("m", host=url)


def test_messages_are_mapped_to_chat_roles():
    msgs = [Message("user", "q"), Message("model", "a"), Message("user", "retry")]
    assert to_chat_messages(msgs, "sys") == [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"}, {"role": "user", "content": "retry"}]


def test_generate_sends_deterministic_options_and_schema():
    sent = []

    def post(url, json, timeout):
        sent.append((url, json))
        return FakeResp({"model": "bist-qa", "message": {"content": "ok"},
                         "prompt_eval_count": 12, "eval_count": 3})

    llm = OllamaClient("bist-qa", http_post=post)
    r1 = llm.generate("soru", system="s", json_schema={"type": "object"})
    r2 = llm.generate("soru", system="s", use_cache=True)
    assert r1.text == "ok" and r1.input_tokens == 12 and r1.output_tokens == 3
    assert not r1.cached and not r2.cached and len(sent) == 2  # never served from a cache
    url, payload = sent[0]
    assert url == "http://127.0.0.1:11434/api/chat" and payload["stream"] is False
    assert payload["options"]["temperature"] == 0.0 and payload["options"]["seed"] == 481
    assert payload["format"] == {"type": "object"} and "format" not in sent[1][1]


def test_errors_are_wrapped():
    def post(url, json, timeout):
        raise requests.ConnectionError("refused")
    with pytest.raises(LocalModelError, match="refused"):
        OllamaClient("m", http_post=post).generate("q")
    assert "error" in OllamaClient("m", http_post=post).describe()
