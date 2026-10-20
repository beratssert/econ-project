from types import SimpleNamespace

import pytest

from bist_harness.llm import (
    FakeLLM,
    GeminiClient,
    LLMResponse,
    Message,
    ResponseCache,
    ToolCall,
    ToolSpec,
)
from bist_harness.llm.client import cache_key
from bist_harness.settings import LLMConfig

TOOL = ToolSpec(
    name="get_stock_history",
    description="OHLCV history",
    parameters={"type": "object", "properties": {"ticker": {"type": "string"}}},
)


def test_fake_llm_returns_scripted_responses_in_order():
    llm = FakeLLM(["first", "second"])
    assert llm.generate("a").text == "first"
    assert llm.generate("b").text == "second"
    with pytest.raises(RuntimeError):
        llm.generate("c")


def test_fake_llm_callable_and_records_calls():
    llm = FakeLLM(lambda msgs: f"echo:{msgs[-1].text}")
    assert llm.generate("hi", system="sys").text == "echo:hi"
    assert llm.calls[0]["system"] == "sys"


def test_cache_key_depends_on_repeat_and_run():
    msgs = [Message(role="user", text="q")]
    base = cache_key(msgs, None, None, "m", "low", "run1", 0)
    assert base != cache_key(msgs, None, None, "m", "low", "run1", 1)
    assert base != cache_key(msgs, None, None, "m", "low", "run2", 0)
    assert base != cache_key(msgs, None, None, "m", "high", "run1", 0)
    assert base == cache_key(msgs, None, None, "m", "low", "run1", 0)


def test_cache_hit_and_disabled_cache(tmp_path):
    cache = ResponseCache(tmp_path)
    llm = FakeLLM(["one", "two", "three"], cache=cache)
    first = llm.generate("q", run_id="r", repeat_idx=0)
    again = llm.generate("q", run_id="r", repeat_idx=0)
    assert again.cached and again.text == first.text == "one"
    other_repeat = llm.generate("q", run_id="r", repeat_idx=1)
    assert other_repeat.text == "two" and not other_repeat.cached
    no_cache = llm.generate("q", run_id="r", repeat_idx=0, use_cache=False)
    assert no_cache.text == "three"


def test_response_roundtrip_with_tool_calls():
    resp = LLMResponse(text="", tool_calls=[ToolCall("x", {"a": 1})], model="m",
                       thinking_level="low", latency_s=0.1)
    restored = LLMResponse.from_dict(resp.to_dict())
    assert restored.tool_calls == [ToolCall("x", {"a": 1})]


class _FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def generate_content(self, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _gemini_response(text=None, call=None):
    from google.genai import types

    parts = []
    if text:
        parts.append(types.Part(text=text))
    if call:
        parts.append(types.Part(function_call=types.FunctionCall(name=call[0], args=call[1])))
    parts.append(types.Part(text="hidden reasoning", thought=True))
    content = types.Content(role="model", parts=parts)
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=content)],
        usage_metadata=SimpleNamespace(prompt_token_count=11, candidates_token_count=7),
    )


def _client(outcomes, **kw):
    models = _FakeModels(outcomes)
    client = GeminiClient(
        config=LLMConfig(model="gemini-3.8-flash", thinking_level="low", api_key="k"),
        client=SimpleNamespace(models=models),
        sleep=lambda s: None,
        **kw,
    )
    return client, models


def test_gemini_config_is_fixed():
    client, models = _client([_gemini_response(text="ok")])
    client.generate("hi", system="be careful", tools=[TOOL])
    config = models.requests[0]["config"]
    assert config.temperature == 0.0
    assert config.seed is not None
    assert config.thinking_config.thinking_level.value == "LOW"
    assert config.automatic_function_calling.disable is True
    assert config.tools[0].function_declarations[0].name == "get_stock_history"
    assert models.requests[0]["model"] == "gemini-3.8-flash"


def test_gemini_parses_text_tool_calls_and_skips_thoughts():
    client, _ = _client([_gemini_response(text="answer", call=("calc", {"x": 2}))])
    resp = client.generate("q")
    assert resp.text == "answer"
    assert resp.tool_calls == [ToolCall("calc", {"x": 2})]
    assert (resp.input_tokens, resp.output_tokens) == (11, 7)
    assert resp.raw["role"] == "model"


def test_gemini_retries_then_succeeds():
    client, models = _client([RuntimeError("429"), _gemini_response(text="ok")])
    assert client.generate("q").text == "ok"
    assert len(models.requests) == 2


def test_gemini_raises_after_max_retries():
    client, _ = _client([RuntimeError("down")] * 3, max_retries=2)
    with pytest.raises(RuntimeError, match="failed after retries"):
        client.generate("q")


def test_to_contents_converts_tool_turns():
    contents = GeminiClient.to_contents(
        [
            Message(role="user", text="q"),
            Message(role="model", tool_calls=[ToolCall("calc", {"x": 1})]),
            Message(role="tool", tool_name="calc", tool_result=42),
        ]
    )
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1].parts[0].function_call.name == "calc"
    assert contents[2].parts[0].function_response.response == {"result": 42}


def test_model_raw_content_is_replayed_verbatim():
    client, _ = _client([_gemini_response(call=("calc", {"x": 1}))])
    msg = client.generate("q").as_message()
    contents = GeminiClient.to_contents([msg])
    assert contents[0].parts[0].function_call.name == "calc"


def test_missing_api_key_raises(monkeypatch):
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiClient(config=LLMConfig(api_key=None))


@pytest.mark.network
def test_live_gemini_smoke():
    client = GeminiClient()
    assert client.generate("Reply with OK", use_cache=False).text


def test_real_client_is_created_with_request_timeout(monkeypatch):
    from google import genai

    from bist_harness.llm.client import REQUEST_TIMEOUT_MS

    created = {}

    class Dummy:
        def __init__(self, api_key, http_options):
            created["timeout"] = http_options.timeout

    monkeypatch.setattr(genai, "Client", Dummy)
    GeminiClient(config=LLMConfig(api_key="k"))
    assert created["timeout"] == REQUEST_TIMEOUT_MS
