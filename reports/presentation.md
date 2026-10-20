---
marp: true
paginate: true
title: Integrated BIST 100 Agentic Financial Analytics Harness
---

# Integrated BIST 100 Agentic Financial Analytics Harness

CSE-481 Engineering Economics — Akdeniz University — 2026

**Hanifi Berat Sert — 20230808617**
**Halit Dündar — 20230808620**

*Educational research system — no orders, no investment advice*

---

## The question we answer

Not "BUY or SELL?" but:

- Is a stock lagging a strong sector — and did such laggards catch up historically?
- Do weekday / multi-day patterns repeat out of sample?
- Do technical reversals repeat once the market move is removed?
- How do quarterly financial changes relate to post-disclosure prices?

Output = one of 8 educational analytical states (HOLD, WATCH, INVESTIGATE,
POTENTIAL_CATCH_UP_CANDIDATE, …, ANALYSIS_UNSAFE).

---

## Core principle

**LLM explains. Python calculates. The harness controls. Backtests verify.
Evidence is logged. A human decides.**

- 15 deterministic MCP tools, all point-in-time (`as_of`)
- 17 ordered harness states + `ABORTED` for safe failure
- The analytical state comes from **rules over committed evidence**, not from the LLM
- Every number in an explanation is verified against tool outputs

---

## Architecture

```
Orchestrator ─┬─ Market/Sector ─┬─ Evidence builder ─ Risk & quality gate
              ├─ Fundamental/Macro                         │
              ├─ News/Speech                     Strategy/Backtest agent
              └─ Strategy                                  │
                                         Human review → decision log → replay
──────────── 15 MCP tools over frozen, point-in-time data ────────────
```

---

## Data — frozen 2026-10-16, point-in-time

- Prices: Yahoo, cleaned (cancelled 2023-02-08 session, unadjusted splits repaired)
- Fundamentals: 14 tickers × 7 TMS 29 periods, typed from KAP reports —
  **1,053 / 1,057 values verified against the PDFs**, 1 entry error fixed
- Macro: TCMB EVDS (FX, CPI 2025=100), repo-rate table, FRED — usable only after publication
- News: 6,278 KAP disclosures (metadata only)
- Every indicator passes a truncation test: `f(x[:t])[t] == f(x)[t]`

---

## Research discipline

- 24 hypotheses **pre-registered and hash-locked before downloading data**
- Train 2020–23 → validation 2024 → **test 2025–26 opened once per family (logged)**
- Non-overlapping events, day-clustered bootstrap, Benjamini–Hochberg FDR
- Relative outcomes because nominal TRY drifts with 30–75% inflation

---

## Scenario 1 — sector catch-up

![w:900](figures/scenario1_catchup.png)

Significant in train and test, **not in 2024**; ~50% of signals are false positives.

---

## Scenario 2 — calendar patterns

- Monday effect: **+ in train, − in 2024, nothing in test**
- Multi-day rebounds mostly disappear once nominal drift is removed
- Lesson: patterns found by searching many combinations do not survive out of sample

---

## Scenario 3 — technical reversals

![w:900](figures/scenario3_raw_vs_adjusted.png)

Raw returns look significant — **after removing the XU100 move, nothing survives**.

---

## Scenario 4 — fundamentals and price reaction

![w:850](figures/scenario4_car_by_tercile.png)

Top revenue-growth tercile: +5 to +6 pp 20-day CAR vs bottom — right direction,
**not significant** with ~70 disclosures.

---

## Backtests — same rules for every variant

![w:850](figures/backtest_equity_common.png)

No variant beats XU100 after costs; costs ≈ the signals' gross edge.

---

## Harness experiments A–E

![w:820](figures/experiments_error_rates.png)

Same LLM, five architectures: hallucinated numbers 43% → 0.7%, unsupported conclusions → 0%,
replay identical 20/20 — at ~13× the LLM calls.

---

## Live demo (≈3 minutes)

```bash
python scripts/demo_catchup.py --as-of 2026-06-15   # LLM + human review
```

1. Screen laggards of strong peer groups
2. Walk through the 17 states, committed evidence E1…En, gate
3. Human ACCEPT / MODIFY / REJECT → logged
4. Replay → identical tools, evidence and conclusion
5. Fault injection → HARD_BLOCK → ABORTED, no explanation

---

## What we learned

| Distinction | Our evidence |
|---|---|
| Prediction ≠ profitable strategy | catch-up exists on average, strategy still trails XU100 |
| Backtest ≠ future guarantee | variant B: strong 2020–23, gone in 2024–26 |
| LLM confidence ≠ probability | rules decide; numbers are verified |
| Expert commentary ≠ fact | claims labelled verified / contradicted / opinion |

---

## Limitations

- Survivorship bias (2026 index members), regime shifts
- ~7 fundamental seasons, no holdout for Scenario 4
- Variant E (news/speech) not historically testable
- One LLM, one thinking level; temperature 0 ≠ full determinism
- No instructor-approved video list before the freeze

**Thank you — questions?**
