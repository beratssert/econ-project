"""Register the fine-tuned model with the local Ollama server (base + LoRA adapter).

    python scripts/build_ollama_model.py [--llama-cpp ~/llama.cpp]

Steps (all local; the base config is fetched from Hugging Face once if not cached):
1. convert finetune/adapter (PEFT safetensors) to a GGUF LoRA with llama.cpp's
   convert_lora_to_gguf.py  ->  finetune/adapter/adapter.gguf
2. write finetune/Modelfile: FROM <ollama base> + ADAPTER adapter.gguf + deterministic params
3. ollama create <name> -f finetune/Modelfile
Prerequisites: `ollama pull qwen2.5:7b-instruct-q4_K_M`, a llama.cpp checkout and
`pip install -r <llama.cpp>/requirements/requirements-convert_lora_to_gguf.txt`.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from bist_harness.qa.model_info import load_model_config
from bist_harness.settings import PROJECT_ROOT

FT = PROJECT_ROOT / "finetune"


def modelfile(base: str, adapter: str, gen: dict) -> str:
    return (f"FROM {base}\nADAPTER {adapter}\n"
            f"PARAMETER temperature {gen['temperature']}\nPARAMETER seed {gen['seed']}\n"
            f"PARAMETER num_ctx {gen['num_ctx']}\nPARAMETER top_k 1\n")


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cpp", default=str(Path.home() / "llama.cpp"))
    ap.add_argument("--skip-convert", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_model_config()
    adapter_dir = PROJECT_ROOT / Path(cfg["adapter"]["path"]).parent
    if not (adapter_dir / "adapter_model.safetensors").exists():
        sys.exit(f"no adapter in {adapter_dir}; unzip bist_adapter.zip there first")
    gguf = adapter_dir / "adapter.gguf"
    if not args.skip_convert:
        conv = Path(args.llama_cpp).expanduser() / "convert_lora_to_gguf.py"
        if not conv.exists():
            sys.exit(f"{conv} not found; git clone --depth 1 "
                     "https://github.com/ggml-org/llama.cpp ~/llama.cpp")
        run([sys.executable, str(conv), str(adapter_dir), "--outfile", str(gguf),
             "--outtype", "f16", "--base-model-id", cfg["base_model"]["name"]])
    if shutil.which("ollama") is None:
        sys.exit("ollama is not installed (brew install ollama, or the macOS app)")
    mf = FT / "Modelfile"
    mf.write_text(modelfile(cfg["ollama"]["base_only_model"], str(gguf), cfg["generation"]))
    run(["ollama", "create", cfg["ollama"]["model"], "-f", str(mf)])
    print(f"ready: ollama run {cfg['ollama']['model']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
