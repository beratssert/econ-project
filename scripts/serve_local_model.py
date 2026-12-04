"""Serve the fine-tuned model locally: base GGUF + LoRA adapter applied at run time.

    python scripts/serve_local_model.py            # convert the adapter if needed, then serve
    python scripts/serve_local_model.py --convert-only
    python scripts/serve_local_model.py --adapter v2   # or env BIST_ADAPTER=v2

1. finetune/adapter/adapter_model.safetensors (the delivered PEFT adapter) is converted to a
   GGUF LoRA with llama.cpp's convert_lora_to_gguf.py -> finetune/adapter/adapter.gguf
   (needs a llama.cpp checkout with its converter requirements; base config fetched once).
2. The base model GGUF is the one Ollama downloaded (`ollama pull qwen2.5:7b-instruct-q4_K_M`).
3. `llama-server -m <base.gguf> --lora adapter.gguf` listens on 127.0.0.1:8081 only.
Ollama 0.40 no longer loads LoRA adapters, so llama.cpp applies the adapter instead.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from bist_harness.qa.model_info import load_model_config
from bist_harness.settings import PROJECT_ROOT


def base_gguf(ollama_name: str) -> str:
    out = subprocess.run(["ollama", "show", ollama_name, "--modelfile"], capture_output=True,
                         text=True, check=True).stdout
    for line in out.splitlines():
        if line.startswith("FROM /"):
            return line.split(" ", 1)[1].strip()
    raise SystemExit(f"no GGUF path for {ollama_name}; run: ollama pull {ollama_name}")


def server_command(base: str, adapter: str, host_url: str, num_ctx: int) -> list[str]:
    u = urlparse(host_url)
    return ["llama-server", "-m", base, "--lora", adapter, "--host", u.hostname,
            "--port", str(u.port), "-c", str(num_ctx), "-ngl", "99", "--jinja"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cpp", default=str(Path.home() / "llama.cpp"))
    ap.add_argument("--convert-only", action="store_true")
    ap.add_argument("--adapter", help="adapter name from config/local_model.yaml (v1, v2)")
    args = ap.parse_args(argv)
    cfg = load_model_config(adapter=args.adapter)
    print(f"adapter: {cfg.get('adapter_name', 'default')} "
          f"(prompt {cfg.get('prompt_version', 'qa-v1')})", flush=True)
    adapter_dir = PROJECT_ROOT / Path(cfg["adapter"]["path"]).parent
    gguf = PROJECT_ROOT / cfg["adapter"]["gguf"]
    if not (adapter_dir / "adapter_model.safetensors").exists():
        sys.exit(f"no adapter in {adapter_dir}; unzip bist_adapter.zip into finetune/")
    if not gguf.exists():
        root = Path(args.llama_cpp).expanduser()
        py = root / ".venv" / "bin" / "python"
        cmd = [str(py if py.exists() else sys.executable), str(root / "convert_lora_to_gguf.py"),
               str(adapter_dir), "--outfile", str(gguf), "--outtype", "f16",
               "--base-model-id", cfg["base_model"]["name"]]
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    if args.convert_only:
        return 0
    if shutil.which("llama-server") is None:
        sys.exit("llama-server not found (brew install llama.cpp)")
    cmd = server_command(base_gguf(cfg["llamacpp"]["base_gguf"]), str(gguf),
                         cfg["llamacpp"]["host"], cfg["generation"]["num_ctx"])
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
