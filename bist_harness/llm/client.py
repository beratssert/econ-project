"""LLM access layer.

The model only reasons and explains; it never calculates financial values. One model and one
thinking level are fixed for all experiments. Temperature 0 and a fixed seed reduce, but do not
eliminate, run-to-run variation, so the response cache key includes run_id and repeat_idx and the
cache is disabled for reproducibility measurements.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from bist_harness.settings import DATA_DIR, LLMConfig, load_llm_config

DEFAULT_CACHE_DIR = DATA_DIR / "cache" / "llm"
DEFAULT_SEED = 481
REQUEST_TIMEOUT_MS = 90_000


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class Message:
    """One conversation turn.

    role: 'user', 'model' or 'tool'. Model turns may carry `raw`, the provider's serialized
    content, so that provider metadata (e.g. thought signatures) can be sent back unchanged.
    """

    role: str
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_name: str | None = None
    tool_result: Any = None
    raw: dict | None = None


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    model: str
    thinking_level: str
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    raw: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> LLMResponse:
        data = dict(data)
        data["tool_calls"] = [ToolCall(**tc) for tc in data.get("tool_calls", [])]
        return cls(**data)

    def as_message(self) -> Message:
        return Message(role="model", text=self.text or None, tool_calls=self.tool_calls,
                       raw=self.raw)


class LLMClient(Protocol):
    model: str
    thinking_level: str

    def generate(
        self,
        messages: Sequence[Message] | str,
        system: str | None = None,
        tools: Sequence[ToolSpec] | None = None,
        run_id: str = "default",
        repeat_idx: int = 0,
        use_cache: bool = True,
    ) -> LLMResponse: ...


def _normalize(messages: Sequence[Message] | str) -> list[Message]:
    if isinstance(messages, str):
        return [Message(role="user", text=messages)]
    return list(messages)


def _message_payload(m: Message) -> dict:
    return {
        "role": m.role,
        "text": m.text,
        "tool_calls": [asdict(tc) for tc in m.tool_calls],
        "tool_name": m.tool_name,
        "tool_result": m.tool_result,
    }


def cache_key(
    messages: Sequence[Message],
    system: str | None,
    tools: Sequence[ToolSpec] | None,
    model: str,
    thinking_level: str,
    run_id: str,
    repeat_idx: int,
) -> str:
    payload = {
        "messages": [_message_payload(m) for m in messages],
        "system": system,
        "tools": [asdict(t) for t in tools or []],
        "model": model,
        "thinking_level": thinking_level,
        "run_id": run_id,
        "repeat_idx": repeat_idx,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


class ResponseCache:
    """Disk cache of LLM responses, one JSON file per key."""

    def __init__(self, directory: Path = DEFAULT_CACHE_DIR):
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> LLMResponse | None:
        path = self._path(key)
        if not path.exists():
            return None
        response = LLMResponse.from_dict(json.loads(path.read_text()))
        response.cached = True
        return response

    def put(self, key: str, response: LLMResponse) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(key).write_text(json.dumps(response.to_dict(), default=str))


class _CachingMixin:
    model: str
    thinking_level: str
    cache: ResponseCache | None

    def generate(
        self,
        messages: Sequence[Message] | str,
        system: str | None = None,
        tools: Sequence[ToolSpec] | None = None,
        run_id: str = "default",
        repeat_idx: int = 0,
        use_cache: bool = True,
    ) -> LLMResponse:
        msgs = _normalize(messages)
        key = cache_key(msgs, system, tools, self.model, self.thinking_level, run_id, repeat_idx)
        if use_cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        response = self._generate(msgs, system, tools)
        if use_cache and self.cache is not None:
            self.cache.put(key, response)
        return response

    def _generate(
        self, messages: list[Message], system: str | None, tools: Sequence[ToolSpec] | None
    ) -> LLMResponse:
        raise NotImplementedError


class FakeLLM(_CachingMixin):
    """Deterministic stand-in for tests.

    `responses` is a list consumed in order (str or LLMResponse) or a callable that receives
    the message list and returns a str or LLMResponse.
    """

    def __init__(
        self,
        responses: Sequence[str | LLMResponse] | Callable[[list[Message]], str | LLMResponse],
        model: str = "fake-model",
        thinking_level: str = "low",
        cache: ResponseCache | None = None,
    ):
        self.responses = responses if callable(responses) else list(responses)
        self.model = model
        self.thinking_level = thinking_level
        self.cache = cache
        self.calls: list[dict] = []

    def _generate(self, messages, system, tools):
        self.calls.append({"messages": messages, "system": system, "tools": tools})
        if callable(self.responses):
            out = self.responses(messages)
        else:
            if not self.responses:
                raise RuntimeError("FakeLLM ran out of scripted responses")
            out = self.responses.pop(0)
        if isinstance(out, LLMResponse):
            return out
        return LLMResponse(text=out, tool_calls=[], model=self.model,
                           thinking_level=self.thinking_level, latency_s=0.0)


class GeminiClient(_CachingMixin):
    """Google Gemini wrapper with fixed model, thinking level, temperature and seed.

    Automatic function calling is disabled: the harness executes tools, never the SDK.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        cache: ResponseCache | None = None,
        max_retries: int = 4,
        backoff_s: float = 2.0,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.config = config or load_llm_config()
        self.model = self.config.model
        self.thinking_level = self.config.thinking_level
        self.cache = cache
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._sleep = sleep
        if client is None:
            from google import genai

            if not self.config.api_key:
                raise RuntimeError("GEMINI_API_KEY is not set")
            from google.genai import types

            # without a timeout a stalled TLS read blocks forever; timeouts go to the retry loop
            client = genai.Client(api_key=self.config.api_key,
                                  http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
        self._client = client

    def build_config(self, system: str | None, tools: Sequence[ToolSpec] | None):
        from google.genai import types

        declarations = [
            types.FunctionDeclaration(
                name=t.name, description=t.description, parameters_json_schema=t.parameters
            )
            for t in tools or []
        ]
        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            seed=DEFAULT_SEED,
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level.upper()),
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    @staticmethod
    def to_contents(messages: Sequence[Message]) -> list:
        from google.genai import types

        contents = []
        for m in messages:
            if m.role == "model" and m.raw is not None:
                contents.append(types.Content.model_validate(m.raw))
            elif m.role == "model":
                parts = [types.Part(text=m.text)] if m.text else []
                parts += [
                    types.Part(function_call=types.FunctionCall(name=tc.name, args=tc.args))
                    for tc in m.tool_calls
                ]
                contents.append(types.Content(role="model", parts=parts))
            elif m.role == "tool":
                result = m.tool_result if isinstance(m.tool_result, dict) else {
                    "result": m.tool_result
                }
                part = types.Part(
                    function_response=types.FunctionResponse(name=m.tool_name, response=result)
                )
                contents.append(types.Content(role="user", parts=[part]))
            else:
                contents.append(types.Content(role="user", parts=[types.Part(text=m.text or "")]))
        return contents

    def _generate(self, messages, system, tools):
        config = self.build_config(system, tools)
        contents = self.to_contents(messages)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                resp = self._client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except Exception as exc:  # network/quota errors are retried
                last_error = exc
                if attempt < self.max_retries:
                    self._sleep(self.backoff_s * (2**attempt))
                continue
            return self._parse(resp, time.perf_counter() - start)
        raise RuntimeError(f"Gemini request failed after retries: {last_error}") from last_error

    def _parse(self, resp: Any, latency: float) -> LLMResponse:
        text_parts, calls, raw = [], [], None
        candidates = getattr(resp, "candidates", None) or []
        if candidates and candidates[0].content is not None:
            content = candidates[0].content
            raw = content.model_dump(mode="json", exclude_none=True)
            for part in content.parts or []:
                if getattr(part, "thought", None):
                    continue
                if part.text:
                    text_parts.append(part.text)
                call = part.function_call
                if call is not None:
                    calls.append(ToolCall(name=call.name, args=dict(call.args or {})))
        usage = getattr(resp, "usage_metadata", None)
        return LLMResponse(
            text="".join(text_parts),
            tool_calls=calls,
            model=self.model,
            thinking_level=self.thinking_level,
            latency_s=latency,
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
            raw=raw,
        )

    def list_models(self) -> list[str]:
        return [m.name for m in self._client.models.list()]
