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

## Setup

```bash
brew install python@3.11
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # fill in GEMINI_API_KEY and EVDS_API_KEY
```

## Tests

```bash
pytest -q            # offline unit tests
pytest -m network    # optional live data/LLM smoke tests
ruff check .
```
