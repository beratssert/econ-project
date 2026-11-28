# Integrated BIST 100 Agentic Financial Analytics Harness

CSE-481 Engineering Economics — Akdeniz University — Term Project 2026

**Team**
- Hanifi Berat Sert — 20230808617
- Halit Dündar — 20230808620

> **Educational and research use only.** This system does not connect to a broker, does not send
> orders, does not manage money and does not provide personalized investment advice.
> Historical evidence is not a guarantee of future returns.

Core principle: *the LLM reasons and explains, Python tools calculate, the harness controls,
backtests verify, evidence is logged and a human makes the final decision.*

## What is inside

| Layer | Where |
|---|---|
| Frozen, point-in-time data: prices, calendar, fundamentals (manual, KAP-verified), macro (TCMB/EVDS, FRED, TÜİK), KAP news | `bist_harness/data/` |
| Technical indicators (SMA, EMA, RSI, MACD, Bollinger, ATR, KAMA, Supertrend, Ichimoku, support/resistance) | `bist_harness/indicators/` |
| Event framework (8 reversal families) and features | `bist_harness/events/`, `bist_harness/features/` |
| Four mandatory research scenarios, pre-registered hypotheses, one-time test window | `bist_harness/research/`, `config/hypotheses.yaml` |
| Backtest engine (t+1 execution, costs, price limits) and strategy variants A–E | `bist_harness/backtest/` |
| Evidence bundle, numeric citation verifier, risk/data-quality gate | `bist_harness/evidence/`, `bist_harness/quality/` |
| MCP server (15 tools) and stateful harness (17 states + ABORTED) | `bist_harness/mcp_server/`, `bist_harness/harness/` |
| Agents (orchestrator + 5 specialists), memory, decision log, replay | `bist_harness/agents/`, `bist_harness/memory/` |
| Harness experiments A–E | `bist_harness/experiments/` |
| **Local fine-tuned LLM**: question answering (plan → tools → evidence → verified answer), Turkish safety rules, action guard, traces | `bist_harness/qa/`, `bist_harness/llm/local.py` |
| Retrieval knowledge base (rules, methods, sector maps; no numbers) | `rag/knowledge_base.json`, `bist_harness/rag/` |
| Fine-tuning data, QLoRA config, training notebook, LoRA adapter | `finetune/` |
| Five announcement questions: full traces | `traces/` |
| Submission manifest (code, adapter SHA-256, training data, RAG, traces) | `submission.json` |

## Setup

```bash
brew install python@3.11           # the MCP SDK needs Python >= 3.10
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install -e .
cp .env.example .env               # GEMINI_API_KEY, GEMINI_MODEL, GEMINI_THINKING_LEVEL, EVDS_API_KEY
brew install poppler               # optional: pdftotext for the KAP PDF audit
```

`GEMINI_THINKING_LEVEL` must be `low`, `medium` or `high` (`minimal` is rejected).

## Run

```bash
.venv/bin/pytest -q                                   # offline test suite
.venv/bin/ruff check .
.venv/bin/python scripts/check_llm.py                 # verify the LLM configuration

# data
.venv/bin/python scripts/audit_fundamentals.py        # fundamentals vs KAP PDFs
.venv/bin/python scripts/fetch_kap_news.py            # KAP disclosure metadata (2025-)

# research (the test window is opened once per family; see logs/test_window_access.jsonl)
.venv/bin/python scripts/run_scenarios.py             # train + validation only
.venv/bin/python scripts/run_backtests.py
.venv/bin/python scripts/run_context_report.py
.venv/bin/python -m bist_harness.experiments.run_experiments --repeats 2

# harness demo (section 33)
.venv/bin/python scripts/demo_catchup.py --as-of 2026-06-15          # LLM + interactive review
.venv/bin/python scripts/demo_catchup.py --as-of 2026-06-15 --auto --no-llm   # offline
.venv/bin/python scripts/run_decision_log_demo.py
.venv/bin/python -m bist_harness.mcp_server.server   # MCP server over stdio

# documents
.venv/bin/python scripts/build_figures.py
.venv/bin/python scripts/build_notebooks.py
.venv/bin/python scripts/build_data_dictionary.py
```

## Local LLM (final test setup)

The final system answers questions with a **local** fine-tuned model; no cloud model is called
on the question-answering path. Data are cut at the analysis date **2026-09-10** (data period
2024-01-01 – 2026-09-10); any tool date after it is rejected. The older Gemini-based harness
experiments are kept as an earlier stage and are not part of the final system.

```bash
# one-time setup (macOS, Apple Silicon; ~5 GB)
brew install ollama llama.cpp && brew services start ollama
ollama pull qwen2.5:7b-instruct-q4_K_M                 # base model GGUF (Qwen2.5-7B-Instruct, Q4_K_M)
# adapter: unzip bist_adapter.zip into finetune/ (-> finetune/adapter/adapter_model.safetensors)
git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
python3.11 -m venv ~/llama.cpp/.venv
~/llama.cpp/.venv/bin/pip install -r ~/llama.cpp/requirements/requirements-convert_lora_to_gguf.txt

# serve (own terminal): adapter -> GGUF LoRA once, then llama-server on 127.0.0.1:8081
.venv/bin/python scripts/serve_local_model.py

# ask (offline; prints the answer, saves the full trace under traces/live/)
.venv/bin/python scripts/ask.py "THYAO'da 01.01.2024 – 31.12.2025 döneminde ... örüntüsü var mı?"
.venv/bin/python scripts/ask.py --base-only "..."     # same server and weights, adapter switched off

.venv/bin/python scripts/run_traces.py                 # the five announcement questions -> traces/
.venv/bin/python scripts/evaluate_models.py            # base vs fine-tuned -> reports/local_llm/
.venv/bin/python scripts/build_submission.py && .venv/bin/python scripts/verify_submission.py
```

The delivered system needs only `requirements.txt` and calls no cloud API. Gemini
(`requirements-experiments.txt`, `GEMINI_*` in `.env`) is used only to reproduce the earlier
harness experiments A–E and the decision-log demo; the local model replaces it.

Ollama 0.40 no longer loads LoRA adapters, so llama.cpp applies the delivered adapter at run time
on the base GGUF that Ollama downloaded; `--backend ollama` still runs the base model alone.

Fine-tuning data and training (GPU, Kaggle or Colab T4):

```bash
.venv/bin/python scripts/build_rag.py                  # rag/knowledge_base.json
.venv/bin/python scripts/build_finetune_data.py        # finetune/data/*.jsonl + data_card.json
.venv/bin/python scripts/make_training_bundle.py       # finetune/bist_finetune_bundle.zip
# upload the zip, open finetune/train_qlora.ipynb on Kaggle (GPU T4), Run all,
# download bist_adapter.zip and unzip it into finetune/adapter/
```

Optional Hugging Face backend (base model from the local cache + adapter directly):
`pip install -r requirements-local.txt`, then `scripts/ask.py --backend hf`.

## Reports

| Deliverable (section 36) | File |
|---|---|
| Final technical report | `reports/final_report.md` (PDF: `reports/final_report.pdf`) |
| Local fine-tuned model: data, training, runtime, base vs fine-tuned | `reports/local_llm.md`, `reports/local_llm/evaluation.md` |
| Five announcement questions (full traces) and robustness check | `traces/`, `reports/local_llm/robustness/` |
| Classroom presentation | `reports/presentation.pdf` |
| Data dictionary | `reports/data_dictionary.md` |
| Fundamentals data audit | `reports/fundamentals_audit.md` |
| Sector laggard / catch-up | `reports/scenario1_sector_catchup.md` |
| Weekday and multi-day patterns | `reports/scenario2_calendar_patterns.md` |
| Technical reversal events | `reports/scenario3_technical_reversals.md` |
| Quarterly fundamentals and post-disclosure reaction | `reports/scenario4_fundamental_reaction.md` |
| Macro and contextual evidence integration | `reports/macro_context_integration.md` |
| Backtesting results and benchmark comparisons | `reports/backtest_results.md` |
| Decision log and replay demonstration | `reports/decision_log_replay_demo.md` |
| Agent-harness experiment comparison | `reports/experiments/summary.md` |
| Notebooks | `notebooks/` |

The universe and sector map are in `config/universe.yaml`; the frozen data date is 2026-10-16.
