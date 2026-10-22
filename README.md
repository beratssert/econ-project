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

## Reports

| Deliverable (section 36) | File |
|---|---|
| Final technical report | `reports/final_report.md` (PDF: `reports/final_report.pdf`) |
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
