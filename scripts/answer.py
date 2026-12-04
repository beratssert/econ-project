"""One command for a live session: start the local model if needed, answer, save, stop.

    python scripts/answer.py "PGSUS için 2025 boyunca en büyük düşüş neydi?"
    python scripts/answer.py --file sorular.txt            # one question per blank-line block
    python scripts/answer.py --adapter v1 "..."             # older adapter (prompt qa-v1)
    python scripts/answer.py --file sorular.txt --json ~/Desktop/cevaplar.json

For every question it prints the answer, the time it took and the trace path. It writes
<out>/answers.json (one file to hand in: every question, its answer and its full trace)
and <out>/answers.md (readable); --json picks another path for the JSON file.
The llama.cpp server is started with the chosen adapter when none is running and stopped
again at the end (--keep-server leaves it up). A server that already runs a different
adapter is refused, so an answer never comes from another adapter than the trace names.
Everything runs offline on localhost.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def split_questions(text: str) -> list[str]:
    """Blocks separated by blank lines; lines starting with # are comments."""
    blocks, cur = [], []
    for line in text.splitlines():
        if line.strip().startswith("#"):
            continue
        if line.strip():
            cur.append(line.strip())
        elif cur:
            blocks.append(" ".join(cur))
            cur = []
    if cur:
        blocks.append(" ".join(cur))
    return blocks


def loaded_adapter(host: str, get=requests.get) -> str | None:
    """Path of the LoRA the running server applies; None when no server answers."""
    try:
        if get(f"{host}/health", timeout=3).status_code != 200:
            return None
        loras = get(f"{host}/lora-adapters", timeout=10).json()
    except (requests.RequestException, ValueError):
        return None
    return loras[0]["path"] if loras else ""


def same_file(a: str, b: Path) -> bool:
    try:
        return Path(a).resolve() == b.resolve()
    except OSError:
        return False


def wait_ready(host: str, proc, timeout: float = 300, get=requests.get) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited with code {proc.returncode}; see the log")
        try:
            if get(f"{host}/health", timeout=3).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise SystemExit(f"llama-server not ready after {timeout:.0f}s")


def base_path(cfg: dict) -> str:
    """Base model GGUF: the Ollama blob named by its sha256, else ask Ollama for it."""
    lc = cfg["llamacpp"]
    blob = Path.home() / ".ollama" / "models" / "blobs" / f"sha256-{lc.get('base_gguf_sha256')}"
    if blob.exists():
        return str(blob)
    from serve_local_model import base_gguf

    return base_gguf(lc["base_gguf"])


def rel(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def answer_record(i: int, question: str, trace: dict, secs: float, trace_file: Path) -> dict:
    return {"id": f"Q{i:02d}", "question": question, "answer": trace["final_answer"],
            "analytical_state": trace.get("analytical_state"),
            "answer_source": trace.get("answer_source"), "seconds": round(secs, 1),
            "trace_file": rel(trace_file), "trace": trace}


def bundle(records: list[dict], adapter: str, prompt: str) -> dict:
    first = records[0]["trace"] if records else {}
    return {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "analysis_date": first.get("analysis_date"), "adapter": adapter,
            "prompt_version": prompt, "model": first.get("model"),
            "n_questions": len(records), "answers": records}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question", nargs="*")
    ap.add_argument("--file", help="questions, one per blank-line separated block")
    ap.add_argument("--adapter", help="adapter name in config/local_model.yaml (v1, v2)")
    ap.add_argument("--out", help="output folder (default traces/live/<date-time>)")
    ap.add_argument("--json", help="path of the combined JSON (default <out>/answers.json)")
    ap.add_argument("--keep-server", action="store_true", help="leave llama-server running")
    args = ap.parse_args(argv)
    questions = [" ".join(args.question)] if args.question else []
    if args.file:
        questions += split_questions(Path(args.file).read_text(encoding="utf-8"))
    if not questions:
        ap.error("give a question or --file")
    if args.adapter:
        os.environ["BIST_ADAPTER"] = args.adapter  # prompt version follows the adapter

    from ask import ask_once, build_harness, make_client
    from serve_local_model import server_command

    from bist_harness.qa.model_info import load_model_config
    from bist_harness.qa.prompts import prompt_version
    from bist_harness.qa.trace import write_trace

    cfg = load_model_config()
    host = cfg["llamacpp"]["host"]
    gguf = ROOT / cfg["adapter"]["gguf"]
    name = cfg.get("adapter_name", "default")
    log(f"adapter {name} ({gguf.relative_to(ROOT)}), prompt {prompt_version()}")

    out_dir = Path(args.out).resolve() if args.out else \
        ROOT / "traces" / "live" / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = None
    running = loaded_adapter(host)
    if running is not None and not same_file(running, gguf):
        sys.exit(f"a llama-server on {host} runs another adapter ({running}).\n"
                 f"Stop it (Ctrl+C in its window or: pkill llama-server) and run again.")
    if running is None:
        if not gguf.exists():
            sys.exit(f"{gguf} missing; run: python scripts/serve_local_model.py --convert-only"
                     f" --adapter {name}")
        cmd = server_command(base_path(cfg), str(gguf), host, cfg["generation"]["num_ctx"])
        log("starting llama-server (about 20-60 s)")
        with open(out_dir / "llama_server.log", "w") as server_log:
            proc = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            wait_ready(host, proc)
        except BaseException:
            proc.terminate()
            raise
    else:
        log("using the llama-server that is already running")

    json_path = Path(args.json).expanduser().resolve() if args.json else out_dir / "answers.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    report = [f"# Cevaplar ({time.strftime('%d.%m.%Y %H:%M')}, adapter {name})\n"]
    try:
        llm = make_client(argparse.Namespace(base_only=False, backend="llamacpp"), cfg)
        harness = build_harness(llm)
        for i, q in enumerate(questions, 1):
            log(f"soru {i}/{len(questions)}")
            t0 = time.time()
            trace = ask_once(harness, llm, q, f"Q{i:02d}", False, cfg)
            secs = time.time() - t0
            path = out_dir / f"Q{i:02d}.json"
            write_trace(trace, path)
            print(f"\n=== Soru {i} ===\n{q}\n\n--- Cevap ({secs:.0f} sn) ---\n"
                  f"{trace['final_answer']}\n\n(iz dosyası: {rel(path)})", flush=True)
            report.append(f"## Soru {i}\n\n{q}\n\n### Cevap ({secs:.0f} sn)\n\n"
                          f"{trace['final_answer']}\n\nİz: `{rel(path)}`\n")
            (out_dir / "answers.md").write_text("\n".join(report), encoding="utf-8")
            records.append(answer_record(i, q, trace, secs, path))
            # rewritten after every question so a crash keeps the answers so far
            json_path.write_text(json.dumps(bundle(records, name, prompt_version()),
                                            ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        if proc is not None and not args.keep_server:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
            log("llama-server stopped")
    log(f"JSON (teslim için): {rel(json_path)}")
    log(f"okunabilir hali: {rel(out_dir / 'answers.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
