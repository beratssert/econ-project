"""Local model clients: no cloud API, no response cache.

`LlamaCppClient` (base GGUF + LoRA adapter at run time, the default) and `OllamaClient` (base
model only: Ollama 0.40 no longer loads LoRA adapters) talk to servers on this machine only
(localhost); a non-local host is
refused, so the delivered system cannot reach a cloud model by configuration. Responses are
never cached: every call is a real generation, which keeps the trace honest (the same question
asked twice runs the model twice). Temperature 0 and a fixed seed make runs repeatable.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import urlparse

import requests

from bist_harness.llm.client import LLMResponse, Message, ToolSpec

DEFAULT_HOST = "http://127.0.0.1:11434"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_SEED = 481
HttpPost = Callable[..., Any]


class LocalModelError(RuntimeError):
    pass


def assert_local(url: str) -> str:
    host = urlparse(url).hostname
    if host not in LOCAL_HOSTS:
        raise LocalModelError(f"refusing non-local model host {host!r}; the system runs offline")
    return url


def to_chat_messages(messages: Sequence[Message] | str, system: str | None) -> list[dict]:
    msgs = [Message(role="user", text=messages)] if isinstance(messages, str) else list(messages)
    out = [{"role": "system", "content": system}] if system else []
    for m in msgs:
        role = {"model": "assistant", "assistant": "assistant", "tool": "user"}.get(m.role,
                                                                                   "user")
        out.append({"role": role, "content": m.text or ""})
    return out


class OllamaClient:
    """Chat completions from a local Ollama model (e.g. the fine-tuned adapter on its base)."""

    supports_json_schema = True
    thinking_level = "none"

    def __init__(self, model: str, host: str = DEFAULT_HOST, temperature: float = 0.0,
                 seed: int = DEFAULT_SEED, num_ctx: int = 8192, num_predict: int = 2048,
                 timeout_s: float = 900.0, http_post: HttpPost | None = None):
        self.model = model
        self.host = assert_local(host.rstrip("/"))
        self.temperature = temperature
        self.seed = seed
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.timeout_s = timeout_s
        self._post = http_post or requests.post
        self.cache = None  # never cached

    def options(self) -> dict:
        return {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx,
                "num_predict": self.num_predict, "top_k": 1, "top_p": 1.0}

    def generate(self, messages: Sequence[Message] | str, system: str | None = None,
                 tools: Sequence[ToolSpec] | None = None, run_id: str = "default",
                 repeat_idx: int = 0, use_cache: bool = False,
                 json_schema: dict | None = None) -> LLMResponse:
        payload: dict[str, Any] = {"model": self.model,
                                   "messages": to_chat_messages(messages, system),
                                   "stream": False, "options": self.options(),
                                   "keep_alive": "30m"}
        if json_schema is not None:
            payload["format"] = json_schema
        t0 = time.perf_counter()
        try:
            resp = self._post(f"{self.host}/api/chat", json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise LocalModelError(f"local model call failed: {exc}") from exc
        text = (data.get("message") or {}).get("content", "")
        return LLMResponse(text=text, tool_calls=[], model=data.get("model", self.model),
                           thinking_level=self.thinking_level,
                           latency_s=round(time.perf_counter() - t0, 3),
                           input_tokens=int(data.get("prompt_eval_count") or 0),
                           output_tokens=int(data.get("eval_count") or 0), cached=False)

    def describe(self) -> dict:
        """Model name, digest and parameters as reported by the local server (for traces)."""
        try:
            resp = self._post(f"{self.host}/api/show", json={"model": self.model},
                              timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            return {"model": self.model, "error": str(exc)}
        details = data.get("details", {})
        return {"model": self.model, "backend": "ollama", "host": self.host,
                "family": details.get("family"), "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
                "modified_at": data.get("modified_at"),
                "adapter": "ADAPTER" in (data.get("modelfile") or "")}


class LlamaCppClient:
    """Chat completions from a local llama.cpp server running the base GGUF with the LoRA
    adapter loaded (`llama-server -m <base.gguf> --lora adapter.gguf`).

    The adapter is applied at run time, so the delivered adapter file is exactly what runs.
    `lora_scale=0` switches the adapter off per request: the base model on the same weights
    and runtime, for a like-for-like base vs fine-tuned comparison.
    """

    supports_json_schema = True
    thinking_level = "none"

    def __init__(self, model: str, host: str = "http://127.0.0.1:8081",
                 lora_scale: float = 1.0, temperature: float = 0.0, seed: int = DEFAULT_SEED,
                 max_tokens: int = 2048, timeout_s: float = 900.0,
                 http_post: HttpPost | None = None, http_get: HttpPost | None = None):
        self.model = model
        self.host = assert_local(host.rstrip("/"))
        self.lora_scale = lora_scale
        self.temperature, self.seed, self.max_tokens = temperature, seed, max_tokens
        self.timeout_s = timeout_s
        self._post = http_post or requests.post
        self._get = http_get or requests.get
        self.cache = None  # never cached

    def generate(self, messages: Sequence[Message] | str, system: str | None = None,
                 tools: Sequence[ToolSpec] | None = None, run_id: str = "default",
                 repeat_idx: int = 0, use_cache: bool = False,
                 json_schema: dict | None = None) -> LLMResponse:
        payload: dict[str, Any] = {
            "messages": to_chat_messages(messages, system), "temperature": self.temperature,
            "seed": self.seed, "top_k": 1, "top_p": 1.0, "max_tokens": self.max_tokens,
            "cache_prompt": False, "lora": [{"id": 0, "scale": self.lora_scale}]}
        if json_schema is not None:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"schema": json_schema}}
        t0 = time.perf_counter()
        try:
            resp = self._post(f"{self.host}/v1/chat/completions", json=payload,
                              timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise LocalModelError(f"local model call failed: {exc}") from exc
        usage = data.get("usage") or {}
        return LLMResponse(text=data["choices"][0]["message"].get("content") or "",
                           tool_calls=[], model=self.model, thinking_level=self.thinking_level,
                           latency_s=round(time.perf_counter() - t0, 3),
                           input_tokens=int(usage.get("prompt_tokens") or 0),
                           output_tokens=int(usage.get("completion_tokens") or 0))

    def describe(self) -> dict:
        out = {"model": self.model, "backend": "llama.cpp (llama-server)", "host": self.host,
               "lora_scale": self.lora_scale}
        try:
            props = self._get(f"{self.host}/props", timeout=30).json()
            loras = self._get(f"{self.host}/lora-adapters", timeout=30).json()
        except (requests.RequestException, ValueError) as exc:
            return {**out, "error": str(exc)}
        out.update({"base_gguf": props.get("model_path"),
                    "build": props.get("build_info"),
                    "lora_adapters": [a.get("path") for a in loras]})
        return out


class HFAdapterClient:
    """Base model from the local Hugging Face cache plus the LoRA adapter (safetensors), with
    greedy decoding. Works offline (`local_files_only`); needs torch, transformers and peft
    (requirements-local.txt). Slower than Ollama but uses the delivered adapter file as is.
    """

    supports_json_schema = False
    thinking_level = "none"

    def __init__(self, base_model: str, adapter_dir: str | None, seed: int = DEFAULT_SEED,
                 max_new_tokens: int = 2048, device: str | None = None):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise LocalModelError("install requirements-local.txt for the HF backend") from exc
        self.torch = torch
        self.base_model, self.adapter_dir = base_model, adapter_dir
        self.model = f"{base_model}+{adapter_dir}" if adapter_dir else base_model
        self.temperature, self.seed, self.max_new_tokens = 0.0, seed, max_new_tokens
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
        net = AutoModelForCausalLM.from_pretrained(
            base_model, local_files_only=True, torch_dtype=torch.float16
            if self.device != "cpu" else torch.float32)
        if adapter_dir:
            from peft import PeftModel

            net = PeftModel.from_pretrained(net, adapter_dir, is_trainable=False)
        self.net = net.to(self.device).eval()
        self.cache = None

    def generate(self, messages: Sequence[Message] | str, system: str | None = None,
                 tools: Sequence[ToolSpec] | None = None, run_id: str = "default",
                 repeat_idx: int = 0, use_cache: bool = False,
                 json_schema: dict | None = None) -> LLMResponse:
        torch = self.torch
        torch.manual_seed(self.seed)
        chat = to_chat_messages(messages, system)
        ids = self.tokenizer.apply_chat_template(chat, add_generation_prompt=True,
                                                 return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.net.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                    pad_token_id=self.tokenizer.eos_token_id)
        new = out[0, ids.shape[1]:]
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        return LLMResponse(text=text, tool_calls=[], model=self.model,
                           thinking_level=self.thinking_level,
                           latency_s=round(time.perf_counter() - t0, 3),
                           input_tokens=int(ids.shape[1]), output_tokens=int(new.shape[0]))

    def describe(self) -> dict:
        return {"model": self.model, "backend": "transformers+peft", "base": self.base_model,
                "adapter_dir": self.adapter_dir, "device": self.device}
