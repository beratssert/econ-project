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


def test_hf_client_runs_greedy_with_adapter(monkeypatch):
    import sys
    import types

    class T:  # minimal tensor stand-in
        def __init__(self, n):
            self.shape = (1, n)

        def to(self, device):
            return self

        def __getitem__(self, idx):
            return T2()

    class T2:
        shape = (3,)

    calls = {}

    class Tok:
        eos_token_id = 0

        @classmethod
        def from_pretrained(cls, name, local_files_only):
            calls["tok_offline"] = local_files_only
            return cls()

        def apply_chat_template(self, chat, add_generation_prompt, return_tensors):
            calls["chat"] = chat
            return T(5)

        def decode(self, ids, skip_special_tokens):
            return "yanıt"

    class Net:
        def to(self, d):
            return self

        def eval(self):
            return self

        def generate(self, ids, max_new_tokens, do_sample, pad_token_id):
            calls["do_sample"] = do_sample
            return T(8)

    class AutoModel:
        @staticmethod
        def from_pretrained(name, local_files_only, torch_dtype):
            calls["model_offline"] = local_files_only
            return Net()

    class Peft:
        @staticmethod
        def from_pretrained(net, adapter, is_trainable):
            calls["adapter"] = adapter
            return net

    torch = types.SimpleNamespace(
        float16="f16", float32="f32", manual_seed=lambda s: calls.setdefault("seed", s),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        no_grad=lambda: __import__("contextlib").nullcontext())
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoModelForCausalLM=AutoModel, AutoTokenizer=Tok))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=Peft))
    from bist_harness.llm.local import HFAdapterClient

    llm = HFAdapterClient("Qwen/Qwen2.5-7B-Instruct", "adapter/")
    r = llm.generate("soru", system="s")
    assert r.text == "yanıt" and r.output_tokens == 3 and r.input_tokens == 5
    assert calls["tok_offline"] and calls["model_offline"] and calls["adapter"] == "adapter/"
    assert calls["do_sample"] is False and calls["seed"] == 481
    assert calls["chat"][0] == {"role": "system", "content": "s"}


def test_llamacpp_client_switches_adapter_and_sends_schema():
    from bist_harness.llm.local import LlamaCppClient

    sent = []

    def post(url, json, timeout):
        sent.append((url, json))
        return FakeResp({"choices": [{"message": {"content": "{}"}}],
                         "usage": {"prompt_tokens": 9, "completion_tokens": 2}})

    def get(url, timeout):
        return FakeResp({"model_path": "/b.gguf", "build_info": "b1"} if url.endswith("props")
                        else [{"id": 0, "path": "/a.gguf", "scale": 1.0}])

    ft = LlamaCppClient("bist-qa", http_post=post, http_get=get)
    base = LlamaCppClient("base", lora_scale=0.0, http_post=post, http_get=get)
    r = ft.generate("q", system="s", json_schema={"type": "object"})
    base.generate("q")
    assert r.input_tokens == 9 and not r.cached and ft.cache is None
    url, p = sent[0]
    assert url == "http://127.0.0.1:8081/v1/chat/completions"
    assert p["lora"] == [{"id": 0, "scale": 1.0}] and sent[1][1]["lora"][0]["scale"] == 0.0
    assert p["temperature"] == 0.0 and p["seed"] == 481 and p["cache_prompt"] is False
    assert p["max_tokens"] == 2048  # long statement answers must reach the final state line
    assert p["response_format"]["json_schema"]["schema"] == {"type": "object"}
    d = ft.describe()
    assert d["base_gguf"] == "/b.gguf" and d["lora_adapters"] == ["/a.gguf"]
    with pytest.raises(LocalModelError, match="non-local"):
        LlamaCppClient("m", host="http://8.8.8.8:8081")
