# Integrated BIST 100 Agentic Financial Analytics Harness

**Final Technical Report — CSE-481 Engineering Economics, Akdeniz University, 2026**

**Team:** Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620

**Instructor:** Dr. Alper Özcan

> Educational research system. It does not connect to a broker, send orders, manage money or
> give personalized investment advice. All results are historical evidence, not a guarantee of
> future returns.

---

## 1. Summary

We built an educational research system for 30 BIST 100 stocks. Deterministic Python tools
calculate everything, an MCP server exposes 15 point-in-time tools, a stateful harness with 17
ordered states (plus a safe-failure state) controls an LLM, every conclusion is backed by
committed evidence and a data-quality gate, and a human reviews and logs each decision so that
it can be replayed. The four mandatory research scenarios were pre-registered and evaluated
once on a held-out window.

Main findings:

1. **Sector catch-up (Scenario 1)** is the most robust effect: laggards of strong peer groups
   outperformed their peers by about +0.1% to +1.5% over 5–20 sessions in the 2025–26 test
   window (8 of 9 cells significant after FDR), but not in 2024, and with hit rates of only
   51–58% and false-positive rates of 42–49%.
2. **Calendar patterns (Scenario 2)** are unstable: the Monday effect changed sign between
   periods, and multi-day patterns lose most of their effect once nominal-TRY drift is removed.
3. **Technical reversals (Scenario 3)** look significant on raw returns, but **none survives
   market adjustment**: the apparent edge was mostly inflation-driven drift and market beta.
4. **Fundamental changes (Scenario 4)**: top-tercile revenue growth and margin improvement were
   followed by +3 to +6 percentage points higher 20-session abnormal returns, directionally as
   expected but not significant after FDR on ~70 disclosures.
5. **Backtests**: no strategy variant beat XU100 or buy-and-hold after costs in nominal TRY;
   trading costs were of the same order as the signals' gross edge.
6. **Harness experiments**: with the same LLM, moving from a raw LLM to the full harness cut
   invented numbers from 43% to 0.7% and unsupported conclusions to 0%, and made every analysis
   replayable — at about 13 times the LLM calls.

## 2. Problem and scope

The system answers research questions rather than producing BUY/SELL labels: is a stock lagging
a strong sector, do weekday patterns repeat, do technical reversals repeat, how do quarterly
financial changes relate to post-disclosure prices? Its output is a finite educational
analytical state: HOLD, WATCH, INVESTIGATE, POTENTIAL_CATCH_UP_CANDIDATE,
TECHNICAL_REVERSAL_CANDIDATE, FUNDAMENTAL_IMPROVEMENT_CANDIDATE, REJECT_SIGNAL or
ANALYSIS_UNSAFE.

- Universe: the 30 stocks of the assignment (`config/universe.yaml`), plus a price-only peer
  pool (e.g. GARAN, ISCTR, YKBNK, SAHOL, TAVHL) used only to make sector medians robust.
- Data are frozen on **2026-10-16**. Windows: train 2020–2023 (discovery), validation 2024,
  test 2025-01-01 to freeze. Fundamentals cover the TMS 29 period only (2024Q4–2026Q2), as the
  instructor recommended.

## 3. Architecture

![Figure 1: system architecture — agents, evidence and gate, human review, and the MCP tool layer](figures/architecture.svg)

*Figure 1. System architecture: agents propose tool calls and write explanations; deterministic tools calculate; the evidence builder and gate decide what passes; a human reviews and every decision is logged and replayable.*

- **Tools vs workers vs agents.** Data loading, cleaning and indicator calculation are
  deterministic workers (`pipeline.py`, `data/`, `indicators/`). The 15 MCP tools
  (`tools/service.py`, `mcp_server/server.py`) wrap them with point-in-time arguments and a
  per-analysis call log. Agents (`agents/`) only propose tool calls and write explanations.
- **Stateful harness** (`harness/states.py`): START → SELECT_UNIVERSE → LOAD_MARKET_DATA →
  CHECK_DATA_QUALITY → CALCULATE_TECHNICALS → RUN_SECTOR_RELATIVE_ANALYSIS →
  RUN_PATTERN_AND_REVERSAL_ANALYSIS → LOAD_FUNDAMENTALS → LOAD_MACRO_CONTEXT →
  LOAD_NEWS_AND_SPEECH_CONTEXT → BUILD_EVIDENCE → PREVIEW_STRATEGIES → RUN_BACKTEST → RISK_GATE
  → GENERATE_EXPLANATION → HUMAN_REVIEW → LOG_AND_CLOSE. Each state allows only a fixed subset
  of tools; skipping a mandatory state or calling an unpermitted tool is rejected and logged.
  One extra terminal state, **ABORTED**, implements safe failure: a HARD_BLOCK stops the
  workflow before any explanation is generated and goes straight to LOG_AND_CLOSE.
- **Evidence** (`evidence/`): all tool outputs form the *observed context*; fixed templates turn
  a small subset into the *committed evidence* (E1, E2, …). Deterministic rules map committed
  evidence and the gate status to the analytical state. The LLM may cite only committed IDs;
  a verifier checks every number (Turkish/English separators, %, pp, bp, rounding tolerance,
  derived differences and k/n ratios) and rejects forward-looking or advice language. On a
  200-case golden set the verifier had 0% false rejects (Wilson 95% upper bound 3.7%) and 10%
  false accepts (near-miss numbers that coincide with a difference of two evidence values).
- **Gate** (`quality/gate.py`): hard blocks for future financial statements, look-ahead in
  signals, broken or wrong price history, price/financial period mismatch and backtest leakage;
  soft warnings for missing macro data, sparse news, low transcript quality, few historical
  events and small peer groups; outputs PASS, PASS_WITH_WARNINGS, INVESTIGATE, ANALYSIS_UNSAFE,
  HARD_BLOCK.
- **Memory** (`memory/`): temporal (data-version hashes), episodic (full decision records with
  every section-28 field) and procedural (workflow and tool permissions) memory in SQLite.
  `replay_analysis` re-executes the logged tool calls on the frozen data and compares outputs,
  evidence and conclusion; a regenerate mode asks the LLM for a new explanation.
- **LLM**: one fixed model for everything (`gemini-3.8-flash`, thinking level `low`,
  temperature 0, fixed seed). Temperature 0 does not guarantee identical outputs, which is why
  reproducibility is measured rather than assumed.

## 4. Data and point-in-time rules

| Layer | Source | Point-in-time rule |
|---|---|---|
| Prices | Yahoo Finance (yfinance), cached and hashed | causal indicators; truncation tests `f(x[:t])[t] == f(x)[t]` for every indicator/event/feature |
| Calendar | exchange_calendars XIST | bayram closures, half days, short weeks; sequences break at closures |
| Fundamentals | manual entry from KAP reports (14 tickers × 7 periods) | usable from the first session whose 18:00 close follows the KAP timestamp |
| Macro | TCMB EVDS (FX, CPI 2025=100), TCMB repo table, FRED | FX same day; policy rate from effective date; CPI for month M from the 3rd of M+1 |
| News | KAP disclosure metadata | usable from the first close after publication |

Data cleaning found and repaired real problems: Yahoo rows on the cancelled 2023-02-08
session (removed), unadjusted corporate actions (e.g. CCOLA's 1:10 split on 2024-08-01, HEKTS,
AYGAZ, ECILC; repaired and logged), and a missing 2024-04-09 session. The `ta` library's KAMA
has a small look-ahead (wrap-around via `np.roll`); we implemented a causal version.

**Fundamentals audit** (`reports/fundamentals_audit.md`): 1,053 of 1,057 reported values were
found verbatim in the source KAP PDFs; one entry error (TOASO 2025Q2 revenue) was found and
corrected. The ratio between a report's prior-year column and the previous year's report is
1.309–1.321 for every TMS 29 reporter (one CPI restatement factor) and exactly 1.00 for EREGL
and THYAO (USD functional currency), PGSUS (EUR) and AKBNK (bank, BDDK); their growth figures
therefore mix real growth with inflation/FX translation and are analysed separately. Growth is
always measured against the same report's comparative column, never across reports with
different purchasing power. TÜİK rebased CPI to 2025=100 in 2026; the archived 2003=100 EVDS
series stopped in January 2026, so we switched to the chained 2025=100 series.

## 5. Research methodology

- **Pre-registration.** 24 hypotheses in four families (F1–F4) were written in
  `config/hypotheses.yaml` and locked by hash *before any data was downloaded*. New hypotheses
  may only come from the train window and must be marked exploratory.
- **One-time test window.** `TestWindowGuard` opens 2025-01-01 → freeze once per family and logs
  every access (`logs/test_window_access.jsonl`). F1–F4 were opened once with status `locked`.
  F2 and F3 were opened a second time for a drift-adjustment robustness check; that access is
  logged as `post-hoc` and its results are labelled exploratory.
- **Dependence.** Events are thinned to non-overlapping windows per ticker and type; inference
  uses day-clustered bootstrap (all events of a date resampled together), stationary block
  bootstrap for series, permutation and random same-size baselines; every table reports the
  effective number of distinct dates. Benjamini–Hochberg FDR (α = 0.10) is applied within each
  family.
- **Relative outcomes.** Because nominal TRY prices drift with 30–75% annual inflation, the main
  outcomes are relative: stock minus leave-one-out peer median (F1), weekday minus other days
  (F2), and — in the robustness check — event strength minus XU100 (F3) and pattern returns
  minus the unconditional same-horizon return (F2).

## 6. Scenario results

### 6.1 Sector laggard / catch-up (`reports/scenario1_sector_catchup.md`)

A laggard is in the bottom 20% of its leave-one-out peer group over the lookback while the peer
median return is positive. The outcome is its forward return minus the peers' forward median.

| Period | Mean relative return (5–20 sessions) | Hit rate | Significant cells (FDR) |
|---|---|---|---|
| Train 2020–23 | +0.3% to +1.0% | 48–52% | 9 of 9 |
| Validation 2024 | −0.1% to +0.4% | 48–52% | 0 of 9 |
| Test 2025– | +0.1% to +1.5% | 51–58% | 8 of 9 |

The mean effect is positive and significant in two of three periods, but medians are small and
about half of the signals are false positives: laggards that kept underperforming (the report
lists the worst ones). The 2024 failure shows that the effect is regime dependent. Separating
structural from temporary laggards uses fundamentals: a laggard with deteriorating fundamentals
is mapped to REJECT_SIGNAL by the evidence rules.

![Figure 2: mean forward return vs peers after laggard signals (20-day lookback) by period](figures/scenario1_catchup.png)

*Figure 2. Mean forward return vs peers after laggard signals (20-day lookback) by period.*

### 6.2 Weekday and multi-day patterns (`reports/scenario2_calendar_patterns.md`)

The Monday effect was positive in train (+0.34 pp relative to other days, significant),
negative in 2024 (−0.55 pp, significant) and insignificant in the test window — a textbook
pattern that disappears out of sample. Mon–Tue–Wed-down → Thu–Fri rebound and three-down-days →
two-day rebound were significant in train on raw returns, but most of their size was the
general upward nominal drift: after subtracting the unconditional two-day return they shrink to
+0.6 pp and +0.07 pp in train (no longer significant), Mon–Tue–Wed-down stays significant only in
2024 (+1.5 pp), and both are ≈0 and insignificant in the test window. Friday continuation (Friday moving in
the direction of Mon–Thu) was significant only in the test window (55% continuation). We
explicitly note the multiple-testing risk: one strong weekday mechanically shows up as a mirror
effect on the others.

### 6.3 Technical reversals (`reports/scenario3_technical_reversals.md`)

All eight event families of section 8 are detected with the market state at the event and
forward returns at 1, 3, 5 and 10 sessions. On raw direction-adjusted returns several
hypotheses look significant (lower-band touch at 10 sessions, RSI local trough, KAMA cross-up).
**After measuring strength against XU100 over the same window, no reversal hypothesis is
significant in any period** (Figure 3). Upper-band
touches tend to continue rather than reverse. The combined condition of the ASELS example
(lower band + RSI trough + high volume + flattening KAMA) occurred only 8–25 times per period —
too few for any conclusion, which the gate reports as FEW_HISTORICAL_EVENTS.

![Figure 3: reversal strength in the test window, raw vs XU100-adjusted](figures/scenario3_raw_vs_adjusted.png)

*Figure 3. Reversal strength in the test window, raw vs XU100-adjusted.*

### 6.4 Quarterly fundamentals and price reaction (`reports/scenario4_fundamental_reaction.md`)

98 disclosures (14 tickers × 7 periods); the main tests use the 70 TMS 29 non-bank disclosures.
CAR[0,+h] is measured against XU100 and against the leave-one-out sector basket, standard errors
are clustered by disclosure week (31 weeks).

| Hypothesis | 20-session CAR difference | q-value |
|---|---|---|
| H4.1 top vs bottom revenue-growth tercile | +5.4 pp (XU100), +6.4 pp (sector) | 0.14 |
| H4.2 margin up vs down | +2.9 pp (XU100), +4.4 pp (sector) | 0.14–0.25 |
| H4.3 leverage down vs up | −2.8 pp / −2.3 pp (opposite to expectation) | 0.92 |
| H4.4 positive fundamentals with weak vs strong technicals | −1.1 pp (12 vs 26 events) | 0.92 |

The direction matches intuition for growth and margins, but with about seven disclosure seasons
and no separate holdout the evidence is descriptive. Fundamental strength is not a guaranteed
price increase.

![Figure 4: 20-session post-disclosure CAR by revenue-growth tercile](figures/scenario4_car_by_tercile.png)

*Figure 4. 20-session post-disclosure CAR by revenue-growth tercile.*

## 7. Strategies and backtests (`reports/backtest_results.md`)

Rules: signal at the close, execution at the next open, long/flat, 0.15% commission + 0.10%
slippage per side, exits at the first of a 5-session holding period, a strategy exit signal or
an entry − 2×ATR stop, equal weight with at most five positions, limit-up buys skipped and
limit-down sells deferred, Sharpe against the TCMB policy rate.

| Window | Variant | Return | Max drawdown | Trades | vs XU100 |
|---|---|---|---|---|---|
| Common (14 tickers, 2025–) | A technical | +9.7% | −8.1% | 109 | −8.0 pp |
| | B + sector | +3.7% | −12.1% | 188 | −13.9 pp |
| | C/D + fundamentals (+macro) | +6.8% | −5.9% | 78 | −10.8 pp |
| Long (30 stocks, 2020–) | A | +22.9% | −24.3% | 741 | far below |
| | B | +382% | −26.1% | 1,453 | far below XU100 (+911%) |

Variant E (verified news/speech context) cannot be backtested because news and commentary were
not collected point-in-time historically; it is reported as forward preview only. C and D are
identical because the macro hard-risk rule never fired after 2024. Costs dominate: variant B
returns about ×20 before costs, ×4.8 at 0.5% round trip and ×1.1 at twice the costs. Variant
B's good train result disappears in 2024 and 2025–26. In nominal TRY, a strategy that sits in
cash at 0% most of the time cannot keep up with an index that rises with inflation.

![Figure 5: equity of variants A-D on the common window vs XU100](figures/backtest_equity_common.png)

*Figure 5. Equity of variants A-D on the common window vs XU100.*

## 8. Macro and contextual evidence (`reports/macro_context_integration.md`)

The macro layer is point-in-time: FX is usable the same day, the policy rate from its effective
date, the Fed target range from its effective date and CPI for month M from the 3rd of month
M+1 (Figure 6). Inflation peaked above 80% in late 2022 while
the policy rate was below 10% (deeply negative real rates); after mid-2023 the policy rate rose
to 50% and real rates turned positive. The macro hard-risk flag (USD/TRY 20-session change above
5%) fired in 2020–2023 (for example late 2021 and mid-2023) but never after 2024, so it did not
filter any signal in the test window.

The news layer holds 6,278 KAP disclosure records for the 30 stocks from 2025-01-01 to the freeze
date (617 warrant/certificate/fund notices removed as noise); every stock has at least 81 over the
whole period, but an analysis only looks at the last 30 days, where a quiet stock can still have
fewer than three events (KRDMD on 2026-06-15 triggered the SPARSE_NEWS soft warning). Disclosures are tagged by simple keyword rules
(earnings, rates, corporate action, management, regulation, contract, FX, commodity) and are
used only as timestamped context — the evidence builder records how many events occurred, and
original headlines and links are kept. The tagging is transparent but crude: most "rates" tags
are coupon notices of bank debt issues, not monetary-policy news. The speech pipeline (topic,
claim, stance and uncertainty extraction with numeric claim verification) works on a synthetic
fixture; without an instructor-approved video list no expert commentary entered any evidence.

![Figure 6: policy rate and CPI inflation known at each month end](figures/macro_policy_vs_cpi.png)

*Figure 6. Policy rate and CPI inflation known at each month end.*

## 9. Harness experiments A–E (`reports/experiments/summary.md`)

Ten fixed questions (ten stocks, dates in the test window), five architectures, two repeats each,
the same LLM (`gemini-3.8-flash`, thinking `low`) with the response cache switched off:

| Version | Numeric hallucination | Unsupported conclusion | Invalid tool calls | Evidence completeness | Agreement with evidence-based state | Reproducibility | LLM calls / tokens |
|---|---|---|---|---|---|---|---|
| A Raw LLM (data as text) | 43.3% | 10% | – | 0.58 | 0% | 100% | 1 / 2.2k |
| B LLM + tools | 1.4% | 40% | 0% | 0.44 | 10% | 95% | 3.2 / 11.6k |
| C + stateful harness | 10.7% | 25% | 0.4% | 0.62 | 30% | 90% | 13 / 12.4k |
| D + evidence & gate | 0.7% | 0% | 0.4% | 0.62 | 60% | 100% | 13 / 6.5k |
| E + memory & human review | 0.7% | 0% | 0.4% | 0.62 | 60% | 100% | 13 / 6.5k |

(Figure 7.) Tools remove most invented numbers; the
stateful harness alone does not stop unsupported conclusions, because the LLM still chooses the
state; committed evidence, rule-based states and the verifier (D) remove them. E adds memory and
human review: the policy reviewer modified 12 of 20 conclusions (usually to INVESTIGATE because
of contradictions) and every E analysis replayed identically from the log. The raw LLM was
perfectly reproducible and still never matched the evidence — consistency is not correctness.
Where D/E disagree with the deterministic reference they answer INVESTIGATE, i.e. they fail
cautiously. The price is cost: about 13 LLM calls and 41 seconds per analysis instead of one call
and 4 seconds.

![Figure 7: error rates of harness versions A-E](figures/experiments_error_rates.png)

*Figure 7. Error rates of harness versions A-E.*

## 10. Decision log and replay (`reports/decision_log_replay_demo.md`)

Running the section-33 question on 2026-06-15 screened KRDMD, ISMEN, MPARK and AKBNK as laggards
of strong peer groups; the three largest laggards were analysed. For each, the harness passed all
17 states, called 21 tools, committed 11
evidence items, ran the quality gate (PASS or PASS_WITH_WARNINGS: SPARSE_NEWS,
FEW_HISTORICAL_EVENTS), proposed WATCH, and the Gemini explanation passed the verifier. The
policy reviewer accepted ISMEN and modified KRDMD and MPARK to INVESTIGATE because KAMA was
stabilising while the Supertrend was still bearish. Deterministic replay of a logged analysis
reproduced tool outputs, evidence bundle and conclusion exactly; two regenerated explanations
kept the same conclusion with different wording. A fault-injection run in which the
fundamentals tool reported a statement as public 30 days after the analysis date was stopped by
the gate (HARD_BLOCK: FUTURE_FUNDAMENTALS) and closed through ABORTED without any explanation.

## 11. Limitations

1. **Regime shifts.** 2020–22 (negative real rates, FX shocks), 2023–24 (tightening) and
   2025–26 (including the March 2025 shock) are different regimes; results are reported per
   period and several effects do not carry over.
2. **Survivorship bias.** The universe and peer pool reflect 2026 index membership.
3. **Short or changed histories.** Checked for every ticker (TRALT, formerly KOZAL, has full
   history on Yahoo); a minimum-history rule excludes short series from long-window tests.
4. **Shallow fundamentals.** About seven disclosure seasons for 14 tickers, no holdout; Scenario
   4 is exploratory. One entry error was found and corrected; one comparative value could not
   be text-verified because of a broken PDF font. TOASO restated its 2025 comparatives beyond
   the CPI factor after a business combination. Four companies do not apply TMS 29.
5. **Small common window for variants A–D.** Few trades; comparisons are descriptive only.
6. **Variant E is not historically testable** and is forward preview only.
7. **LLM.** Temperature 0 does not give full determinism; all results hold for one model
   (`gemini-3.8-flash`) at one thinking level (`low`). The rule-based state makes conclusions
   reproducible; the wording of explanations is not.
8. **Freeze date.** 2026Q3 statements and the last 20 sessions' forward outcomes are outside
   the data (right-edge events are dropped, never zero-filled).
9. **Measurement.** Nominal TRY under high inflation, Yahoo adjusted prices and opening prices,
   price limits and holidays all affect results; cash earns 0% in backtests.
10. **Speech layer.** No instructor-approved video list was available before the freeze; the
    pipeline is demonstrated on a synthetic fixture and no commentary enters committed evidence.
11. **News.** Only KAP disclosure metadata (no licensed news feed); categories are rule-based.
12. **Post-hoc analyses.** The drift-adjusted checks for Scenarios 2 and 3 were added after the
    test window had been opened once; they are labelled post-hoc and exploratory.

## 12. Lessons — the seven distinctions (section 38)

| Distinction | Where this project shows it |
|---|---|
| Prediction ≠ profitable strategy | Scenario 1 finds a positive average catch-up, yet variant B trails XU100 after costs and cash drag |
| Correlation ≠ causation | Revenue-growth terciles line up with post-disclosure returns, but sector moves and market beta drive much of it; not significant after FDR |
| Backtest ≠ future guarantee | Variant B: strong 2020–23, flat 2024, negative relative to the benchmark in 2025–26 |
| Historical evidence ≠ investment advice | Outputs are analytical states; the verifier rejects advice and forecast wording; a human reviews every state |
| LLM confidence ≠ statistical probability | The LLM never sets the state; numbers it writes are verified, and an unverifiable explanation is replaced by a template |
| Fundamental strength ≠ guaranteed price increase | H4.1–H4.2 effects are directional only; H4.3 (deleveraging) went the other way |
| Expert commentary ≠ verified fact | Speech claims are labelled verified / contradicted / unverifiable / opinion before they can enter evidence |

## 13. Cases that end in INVESTIGATE or ANALYSIS_UNSAFE

- A required layer is missing (e.g. a fundamental-dependent conclusion for a ticker without
  fundamentals) → INVESTIGATE.
- Contradictory evidence (e.g. a laggard whose fundamentals deteriorate, or a stabilising KAMA
  under a bearish Supertrend) → INVESTIGATE or REJECT_SIGNAL.
- Low price coverage or four or more soft warnings → ANALYSIS_UNSAFE.
- Future financial statements, look-ahead or backtest leakage → HARD_BLOCK → ABORTED, with no
  explanation (demonstrated by fault injection in the decision-log report).

## 14. Reproducibility

```bash
.venv/bin/pytest -q                       # offline test suite
.venv/bin/python scripts/run_backtests.py # and the other scripts listed in README.md
```

Data are frozen and hashed; every analysis records the data versions it used and can be
replayed from `reports/data/decision_log_demo.sqlite`.
