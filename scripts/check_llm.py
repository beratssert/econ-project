"""Verify that the configured Gemini model and thinking level are accepted by the API."""

from __future__ import annotations

import sys

from bist_harness.llm import GeminiClient


def main() -> int:
    client = GeminiClient()
    names = client.list_models()
    target = f"models/{client.model}"
    if target not in names:
        print(f"model {client.model} not available; flash models: "
              f"{[n for n in names if 'flash' in n]}")
        return 1
    resp = client.generate("Reply with the single word OK.", use_cache=False)
    print(f"model={resp.model} thinking={resp.thinking_level} latency={resp.latency_s:.2f}s "
          f"reply={resp.text.strip()!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
