# Integrated BIST 100 Agentic Financial Analytics Harness

**Final Technical Report**

CSE-481 Engineering Economics · Akdeniz University · 2026

**Prepared by:** Hanifi Berat Sert (20230808617) · Halit Dündar (20230808620)

**Instructor:** Dr. Alper Özcan

**Data freeze:** 16 October 2026

> This is an educational research system. It does not connect to a broker, place orders, manage
> money or provide personalised investment advice. All results describe historical evidence and
> carry no guarantee of future returns.

---

## Abstract

Large language models (LLMs) can explain financial data fluently, but left unconstrained they
invent figures, skip analytical steps and present unsupported conclusions with confidence. This
report describes a research system for 30 BIST 100 stocks that separates these concerns. All
calculations are performed by deterministic Python tools exposed through a Model Context Protocol
(MCP) server. A stateful harness of 17 ordered states controls the LLM, and every conclusion must
rest on committed evidence that passes a data-quality and risk gate. A human reviewer approves each
conclusion, and the decision is logged so that the analysis can be replayed exactly.

Four pre-registered research questions were tested on data frozen on 16 October 2026, with a
held-out test window from January 2025. Sector catch-up was the most robust effect: laggards of
strong peer groups outperformed their peers by 0.1–1.5% over 5–20 sessions in the test window, but
not in 2024. Calendar effects were unstable, and no technical-reversal hypothesis survived
adjustment for market movements. Fundamental improvements were followed by higher abnormal returns
in the expected direction, but the differences were not significant after multiple-testing
correction. No strategy variant outperformed the XU100 index after transaction costs. In a
controlled comparison using the same LLM, the full harness reduced invented numbers from 43.3% to
0.7% and unsupported conclusions from 10–40% to zero, at roughly thirteen times the number of model
calls.

**Keywords:** agentic systems, LLM verification, point-in-time data, event studies, multiple
testing, Borsa İstanbul, backtesting

## 1. Introduction

The assignment asks for an analytical system that answers research questions about Turkish
equities, rather than one that issues buy or sell signals. The system has to determine whether a
stock is lagging a strong sector, whether weekday and multi-day patterns repeat, whether technical
reversal signals repeat, and how quarterly financial changes relate to subsequent price behaviour.
Its output is restricted to a finite set of educational analytical states: HOLD, WATCH,
INVESTIGATE, POTENTIAL_CATCH_UP_CANDIDATE, TECHNICAL_REVERSAL_CANDIDATE,
FUNDAMENTAL_IMPROVEMENT_CANDIDATE, REJECT_SIGNAL and ANALYSIS_UNSAFE.

The governing design principle is a strict division of labour: the LLM explains, Python
calculates, the harness controls the workflow, backtests verify, evidence is logged and a human
makes the final decision. The contributions of this project are:

1. an MCP tool layer of 15 deterministic, point-in-time tools and a stateful harness that enforces
   the order of analysis and the tools permitted in each state;
2. an evidence and verification layer that prevents the LLM from introducing numbers or
   conclusions that are not supported by tool outputs;
3. a pre-registered evaluation of the four mandatory research scenarios on a held-out test window;
4. a controlled experiment that measures how each architectural layer changes the behaviour of the
   same LLM.

The universe consists of the 30 stocks specified in the assignment. A further pool of price-only
peers (for example GARAN, ISCTR, YKBNK, SAHOL and TAVHL) is used solely to make sector medians
robust. The analysis uses three periods: a training window (2020–2023) for discovery, a validation
window (2024) and a test window (1 January 2025 to the freeze date). Fundamental data cover the
period in which TMS 29 inflation accounting applies, 2024Q4 to 2026Q2, as recommended by the
instructor.

## 2. System Design

### 2.1 Architecture

Figure 1 shows the components and the direction of control. The Financial Orchestrator Agent runs
the workflow and delegates interpretation to four specialist agents (market and sector, fundamental
and macro, news and speech, strategy and backtest). Agents never touch data directly: they request
tool calls and write explanations. The outputs of those calls are turned into committed evidence,
checked by the risk and data-quality gate and passed to human review. Every decision is written to
a decision log from which it can be replayed.

![Figure 1: system architecture](figures/architecture.svg)

*Figure 1. System architecture. Agents propose tool calls and write explanations; deterministic tools calculate; the evidence builder and the gate decide what passes; a human reviews and every decision is logged and replayable.*

The project distinguishes three kinds of component. *Workers* load, clean and transform data and
calculate indicators deterministically. *Tools* wrap the workers with point-in-time arguments and
record every call made during an analysis. *Agents* are LLM roles that may only propose tool calls
and write text. This separation means that no number in a conclusion can originate from the model.

### 2.2 Stateful harness

The harness implements the 17 states of the assignment verbatim (Table 1). Each state permits
only a fixed subset of the 15 tools. Five states are mandatory; an attempt to skip one, or to call
a tool outside the permitted set, is rejected and logged as a violation.

*Table 1. Harness states and the tools permitted in each (mandatory states marked •).*

| # | State | Permitted tools |
|---|---|---|
| 1 | `START` | – |
| 2 | `SELECT_UNIVERSE` | – |
| 3 | `LOAD_MARKET_DATA` | stock history, index history |
| 4 | `CHECK_DATA_QUALITY` • | data-quality check |
| 5 | `CALCULATE_TECHNICALS` | indicators, support and resistance |
| 6 | `RUN_SECTOR_RELATIVE_ANALYSIS` | sector relative-strength rank |
| 7 | `RUN_PATTERN_AND_REVERSAL_ANALYSIS` | reversal events, weekday test |
| 8 | `LOAD_FUNDAMENTALS` | fundamental metrics, fundamental change |
| 9 | `LOAD_MACRO_CONTEXT` | macro context |
| 10 | `LOAD_NEWS_AND_SPEECH_CONTEXT` | news events, speech features |
| 11 | `BUILD_EVIDENCE` • | evidence bundle |
| 12 | `PREVIEW_STRATEGIES` | backtest |
| 13 | `RUN_BACKTEST` • | backtest |
| 14 | `RISK_GATE` • | data-quality check, evidence bundle |
| 15 | `GENERATE_EXPLANATION` | – (LLM only) |
| 16 | `HUMAN_REVIEW` • | – |
| 17 | `LOG_AND_CLOSE` | – |
| + | `ABORTED` | – (terminal safe-failure state) |

One terminal state, ABORTED, was added to implement safe failure. When the gate returns a hard
block, the workflow stops before any explanation is generated and proceeds directly to
LOG_AND_CLOSE, so that a failed analysis is still recorded.

### 2.3 Evidence and verification

All tool outputs of an analysis form its *observed context*. Fixed templates convert a selected
subset into *committed evidence* items, labelled E1, E2 and so on. The analytical state is then
derived by deterministic rules from the committed evidence and the gate status; it is never chosen
by the LLM.

The LLM may cite only committed evidence identifiers. A verifier checks every number in the
explanation against the evidence, allowing for Turkish and English number formats, percentages,
percentage points, basis points, rounding, derived differences and ratios of the form *k/n*. It
also rejects forward-looking or advisory language. If an explanation fails verification, it is
replaced by a template explanation. On a golden set of 200 cases (100 faithful and 100
hallucinated, most of them near-misses), the verifier produced no false rejections (95% Wilson
upper bound 3.7%) and a 10% false-acceptance rate. The residual false acceptances arise when a
near-miss number coincides with the difference between two genuine evidence values.

### 2.4 Quality and risk gate

The gate issues hard blocks for financial statements dated after the analysis date, look-ahead in
signals, broken or inconsistent price histories, mismatches between price and financial-statement
periods, and backtest leakage. It issues soft warnings for missing macro data, sparse news, low
transcript quality, few comparable historical events and small peer groups. Its output is one of
PASS, PASS_WITH_WARNINGS, INVESTIGATE, ANALYSIS_UNSAFE or HARD_BLOCK.

### 2.5 Memory, logging and replay

Three kinds of memory are kept in SQLite: temporal memory (hashes of the data versions used),
episodic memory (complete decision records with every field required by the assignment) and
procedural memory (the workflow and tool permissions). A replay function re-executes the logged
tool calls on the frozen data and compares the outputs, the evidence bundle and the conclusion with
the original. A second mode asks the LLM for a new explanation of the same evidence.

### 2.6 Language model configuration

A single model is used throughout: `gemini-3.8-flash` with thinking level `low`, temperature 0 and
a fixed seed. Because temperature 0 does not guarantee identical outputs, reproducibility is
measured rather than assumed (Section 8).

## 3. Data and Point-in-Time Construction

All data were frozen and hashed on 16 October 2026. Every value enters the analysis only from the
first session at which it would have been publicly known (Table 2).

*Table 2. Data sources and point-in-time rules.*

| Layer | Source | Point-in-time rule |
|---|---|---|
| Prices | Yahoo Finance, cached and hashed | Causal indicators; every indicator, event and feature passes a truncation test, *f(x[:t])[t] = f(x)[t]* |
| Trading calendar | `exchange_calendars` (XIST) | Holiday closures, half days and short weeks; sequences break at closures |
| Fundamentals | Manual entry from KAP filings, 14 tickers × 7 periods | Usable from the first session whose 18:00 close follows the KAP timestamp |
| Macro | TCMB EVDS (FX, CPI 2025=100), TCMB policy-rate table, FRED | FX on the same day; policy rate from its effective date; CPI for month *M* from the 3rd of month *M*+1 |
| News | KAP disclosure metadata | Usable from the first close after publication |

**Data cleaning.** The cleaning stage found and repaired several genuine defects: Yahoo rows on
the cancelled session of 8 February 2023 (removed), unadjusted corporate actions (for example
CCOLA's 1:10 split on 1 August 2024, as well as HEKTS, AYGAZ and ECILC; repaired and logged) and
a missing session on 9 April 2024. The KAMA implementation of the `ta` library contains a small
look-ahead caused by a wrap-around in `np.roll`; a causal implementation was written instead.

**Fundamentals audit.** Of 1,057 reported values, 1,053 were found verbatim in the source KAP
documents. One entry error (TOASO 2025Q2 revenue) was found and corrected. For every TMS 29
reporter, the ratio between a report's prior-year column and the previous year's report lies
between 1.309 and 1.321, a single CPI restatement factor. The ratio is exactly 1.00 for EREGL and
THYAO (US dollar functional currency), PGSUS (euro) and AKBNK (bank, reporting under BDDK rules);
their growth figures mix real growth with inflation and currency translation and are analysed
separately. Growth is always measured against the comparative column of the same report, never
across reports with different purchasing power. Because TÜİK rebased CPI to 2025=100 in 2026 and
the archived 2003=100 series ended in January 2026, the chained 2025=100 series is used.

## 4. Research Methodology

**Pre-registration.** Twenty-four hypotheses in four families (F1–F4) were written down and locked
by hash before any data were downloaded. New hypotheses may be generated only from the training
window and must be labelled exploratory.

**Held-out test window.** A guard opens the test window once per family and logs every access.
All four families were evaluated once under locked status. Families F2 and F3 were opened a second
time for a robustness check that removes nominal drift; that access is logged as post hoc and its
results are reported as exploratory.

**Dependence and inference.** Events are thinned to non-overlapping windows per ticker and event
type. Inference uses a day-clustered bootstrap (all events on the same date are resampled
together), a stationary block bootstrap for time series, permutation tests and random same-size
baselines. Every table reports the effective number of distinct dates. The Benjamini–Hochberg
procedure controls the false discovery rate at α = 0.10 within each family.

**Relative outcomes.** Nominal TRY prices drifted upward with annual inflation of 30–75% during
the sample, which inflates any raw return. The main outcomes are therefore relative: a stock's
return minus its leave-one-out peer median (F1), a weekday's return minus that of other days (F2)
and, in the robustness check, event strength minus XU100 (F3) and pattern returns minus the
unconditional return over the same horizon (F2).

## 5. Research Results

### 5.1 Sector laggards and catch-up

A stock is classified as a laggard when it ranks in the bottom 20% of its leave-one-out peer group
over the look-back period while the peer median return is positive. The outcome is its forward
return minus the forward median return of its peers (Table 3, Figure 2).

*Table 3. Laggard catch-up relative to peers, nine look-back/horizon cells per period.*

| Period | Mean relative return (5–20 sessions) | Hit rate | Significant cells (FDR) |
|---|---|---|---|
| Training, 2020–2023 | +0.3% to +1.0% | 48–52% | 9 of 9 |
| Validation, 2024 | −0.1% to +0.4% | 48–52% | 0 of 9 |
| Test, 2025 onward | +0.1% to +1.5% | 51–58% | 8 of 9 |

The average effect is positive and significant in two of the three periods, but medians are small
and roughly half of the signals are false positives: laggards that continued to underperform. The
failure in 2024 shows that the effect depends on the market regime. Fundamentals are used to
separate structural from temporary laggards; a laggard with deteriorating fundamentals is mapped to
REJECT_SIGNAL by the evidence rules.

![Figure 2: mean forward return versus peers after laggard signals](figures/scenario1_catchup.png)

*Figure 2. Mean forward return versus peers after laggard signals (20-day look-back), by period.*

### 5.2 Weekday and multi-day patterns

The Monday effect was positive in the training window (+0.34 percentage points relative to other
days, significant), negative in 2024 (−0.55 pp, significant) and positive but insignificant in
the test window (+0.13 pp), a textbook example of a pattern that does not survive out of sample.
The sequences "Monday to Wednesday down, then a Thursday–Friday rebound" and "three down days,
then a two-day rebound" were significant in the training window on raw returns, but most of their
size reflected the general upward nominal drift. After subtracting the unconditional two-day
return, they shrink to +0.6 pp and +0.07 pp in training and are no longer significant. The first
remains significant only in 2024 (+1.5 pp), and both are close to zero and insignificant in the
test window. Friday continuation, where Friday moves in the direction of Monday to Thursday, was
significant only in the test window (55% continuation). Because one strong weekday mechanically
produces mirror effects on the others, these results carry an elevated multiple-testing risk.

### 5.3 Technical reversals

All eight event families defined in the assignment are detected, together with the market state at
the event and forward returns over 1, 3, 5 and 10 sessions. On raw, direction-adjusted returns,
several hypotheses appear significant in the test window: the lower Bollinger-band touch at 5 and
10 sessions, the RSI local trough and the KAMA cross-up. Once event strength is measured against
XU100 over the same window, **none of the 11 reversal hypotheses is significant in any period**
(Figure 3). The apparent edge was largely inflation-driven drift and market beta. Upper-band
touches tend to be followed by continuation rather than reversal. The combined condition used in
the assignment's ASELS example (lower-band touch, RSI trough, high volume and a flattening KAMA)
occurred only 8–25 times per period, too few for any conclusion; the gate reports such cases as
FEW_HISTORICAL_EVENTS.

![Figure 3: reversal strength in the test window, raw versus XU100-adjusted](figures/scenario3_raw_vs_adjusted.png)

*Figure 3. Five-session reversal strength in the test window, raw versus XU100-adjusted.*

### 5.4 Quarterly fundamentals and price reaction

The sample contains 98 disclosures (14 tickers × 7 periods); the main tests use the 70 disclosures
of non-bank TMS 29 reporters. The cumulative abnormal return CAR[0,+h] is measured against XU100
and against the leave-one-out sector basket, with standard errors clustered by disclosure week
(Table 4, Figure 4).

*Table 4. Difference in 20-session cumulative abnormal return between groups.*

| Hypothesis | Comparison | Difference vs XU100 / sector | q-value |
|---|---|---|---|
| H4.1 | Top vs bottom revenue-growth tercile | +5.4 pp / +6.4 pp | 0.14 |
| H4.2 | Margin up vs margin down | +2.9 pp / +4.4 pp | 0.14–0.25 |
| H4.3 | Leverage down vs leverage up | −2.8 pp / −2.3 pp (opposite to expectation) | 0.92 |
| H4.4 | Positive fundamentals with weak vs strong technicals (12 vs 26 events) | −1.1 pp | 0.92 |

Revenue growth and margin improvement point in the expected direction. With about seven
disclosure seasons and no separate holdout, however, the evidence is descriptive rather than
confirmatory, and fundamental strength cannot be read as a guarantee of a price increase.

![Figure 4: 20-session post-disclosure CAR by revenue-growth tercile](figures/scenario4_car_by_tercile.png)

*Figure 4. Twenty-session post-disclosure CAR by revenue-growth tercile.*

## 6. Strategy Backtests

All backtests use the same rules. Signals are generated at the close and executed at the next
open, positions are long or flat, and each side costs 0.15% commission plus 0.10% slippage. A
position is closed at the first of a five-session holding period, a strategy exit signal or a stop
at the entry price minus twice the ATR. Capital is split equally across at most five positions,
buys at the upper price limit are skipped and sells at the lower limit are deferred. Sharpe ratios
use the TCMB policy rate as the risk-free rate. Table 5 summarises the results.

*Table 5. Backtest results after costs.*

| Window | Variant | Return | Max. drawdown | Trades | vs XU100 |
|---|---|---|---|---|---|
| Common (14 tickers, 2025–) | A: technical | +9.7% | −8.1% | 109 | −8.0 pp |
| | B: + sector | +3.7% | −12.1% | 188 | −13.9 pp |
| | C/D: + fundamentals (+ macro) | +6.8% | −5.9% | 78 | −10.8 pp |
| Long (30 stocks, 2020–) | A: technical | +22.9% | −24.3% | 741 | far below |
| | B: + sector | +382% | −26.1% | 1,453 | below XU100 (+911%) |

No variant outperformed XU100 or a buy-and-hold portfolio after costs in nominal TRY. Costs
dominate: before costs variant B multiplies capital about twentyfold, at the baseline round-trip
cost of 0.5% about 4.8-fold and at twice that cost only 1.1-fold. Variant B's strong training
result disappears in 2024 and 2025–26. Variants C and D are identical because the macro hard-risk
rule never fired after 2024. Variant E, which adds verified news and commentary, cannot be
backtested because that context was not collected point-in-time historically; it is reported as a
forward preview only. More generally, a strategy that holds cash at 0% for much of the time cannot
keep pace with an index that rises with inflation.

![Figure 5: equity of variants A–D on the common window versus XU100](figures/backtest_equity_common.png)

*Figure 5. Equity of variants A–D on the common window versus XU100.*

## 7. Macro and Contextual Evidence

The macro layer is point-in-time: FX rates are usable on the same day, the policy rate and the
US federal funds target range from their effective dates, and CPI for month *M* from the 3rd of
month *M*+1 (Figure 6). Inflation peaked above 80% in late 2022 while the policy rate was below
10%, implying deeply negative real rates; from mid-2023 the policy rate rose to 50% and real rates
turned positive. The macro hard-risk flag (a 20-session USD/TRY change above 5%) fired repeatedly
between 2020 and 2023 but never after 2024, so it filtered no signal in the test window.

![Figure 6: policy rate and CPI inflation known at each month end](figures/macro_policy_vs_cpi.png)

*Figure 6. Policy rate and CPI inflation as known at each month end.*

The news layer contains 6,278 KAP disclosures for the 30 stocks from January 2025 to the freeze
date, after removing 617 notices about warrants, certificates, funds and debt instruments as
noise. Every stock has at least 81 disclosures over the whole period, but an analysis considers
only the preceding 30 days, in which a quiet stock may have fewer than three; KRDMD on 15 June 2026
triggered the SPARSE_NEWS warning for this reason. Disclosures are tagged by transparent keyword
rules (earnings, rates, corporate action, management, regulation, contract, FX, commodity) and are
used only as timestamped context: the evidence builder records how many events occurred, and the
original headlines and links are retained. The tagging is deliberately simple and therefore crude;
most "rates" tags, for example, are coupon notices for bank debt issues rather than monetary-policy
news. The speech pipeline, which extracts topics, claims, stance and uncertainty and verifies
numeric claims, was demonstrated on a synthetic fixture only, because no instructor-approved video
list was available before the freeze. No expert commentary entered any committed evidence.

## 8. Harness Experiments

Ten fixed questions (ten stocks, with dates in the test window) were answered by five
architectures, twice each, using the same model with the response cache disabled (Table 6).

*Table 6. Harness experiments A–E (20 runs per version).*

| Version | Invented numbers | Unsupported conclusions | Invalid tool calls | Evidence completeness | Agreement with reference state | Reproducibility | LLM calls / tokens |
|---|---|---|---|---|---|---|---|
| A: raw LLM, data as text | 43.3% | 10% | – | 0.58 | 0% | 100% | 1 / 2.2k |
| B: + tools | 1.4% | 40% | 0% | 0.44 | 10% | 95% | 3.2 / 11.6k |
| C: + stateful harness | 10.7% | 25% | 0.4% | 0.62 | 30% | 90% | 13 / 12.4k |
| D: + evidence and gate | 0.7% | 0% | 0.4% | 0.62 | 60% | 100% | 13 / 6.5k |
| E: + memory and human review | 0.7% | 0% | 0.4% | 0.62 | 60% | 100% | 13 / 6.5k |

Tool access removes most invented numbers. The stateful harness alone does not prevent unsupported
conclusions, because in version C the LLM still chooses the analytical state; committed evidence,
rule-based states and the verifier (version D) eliminate them. Version E adds memory and human
review: the policy reviewer modified 12 of 20 conclusions, usually to INVESTIGATE because of
contradictory evidence, and every analysis replayed identically from the log. The raw LLM was
perfectly reproducible yet never agreed with the evidence-based reference state, which shows that
consistency is not correctness. Where versions D and E disagree with the reference, they answer
INVESTIGATE, failing cautiously rather than confidently. The cost is roughly 13 LLM calls and 41
seconds per analysis, against one call and 4 seconds for the raw model (Figure 7).

![Figure 7: error rates of harness versions A–E](figures/experiments_error_rates.png)

*Figure 7. Error rates of harness versions A–E.*

## 9. Decision Log and Replay Demonstration

The assignment's reference question was run for 15 June 2026. The screen identified KRDMD, ISMEN,
MPARK and AKBNK as laggards of strong peer groups, and the three largest laggards were analysed in
full. Each analysis passed all 17 states, made 21 tool calls, committed 11 evidence items and
passed the quality gate (PASS or PASS_WITH_WARNINGS, with SPARSE_NEWS or FEW_HISTORICAL_EVENTS).
The rules proposed WATCH in all three cases, and every Gemini explanation passed the verifier. The
policy reviewer accepted ISMEN and modified KRDMD and MPARK to INVESTIGATE, because KAMA was
stabilising while the Supertrend indicator remained bearish.

Deterministic replay of a logged analysis reproduced the tool outputs, the evidence bundle and the
conclusion exactly; two regenerated explanations kept the same conclusion with different wording.
In a fault-injection run, the fundamentals tool reported a statement as published 30 days after the
analysis date. The gate stopped the analysis with HARD_BLOCK (FUTURE_FUNDAMENTALS), and the workflow
closed through ABORTED without generating any explanation.

## 10. Discussion

The results illustrate each of the seven distinctions the assignment asks students to draw
(Table 7).

*Table 7. The seven distinctions and where the project demonstrates them.*

| Distinction | Evidence from this project |
|---|---|
| Prediction ≠ profitable strategy | Scenario 1 finds a positive average catch-up, yet variant B trails XU100 after costs and cash drag |
| Correlation ≠ causation | Revenue-growth terciles line up with post-disclosure returns, but sector moves and market beta explain much of it, and the effect is not significant after FDR |
| Backtest ≠ future guarantee | Variant B is strong in 2020–2023, flat in 2024 and behind the benchmark in 2025–26 |
| Historical evidence ≠ investment advice | Outputs are analytical states; the verifier rejects advisory and forecasting language; a human reviews every state |
| LLM confidence ≠ statistical probability | The LLM never sets the state; numbers it writes are verified, and an unverifiable explanation is replaced by a template |
| Fundamental strength ≠ guaranteed price increase | H4.1 and H4.2 are directional only; H4.3 (deleveraging) went the opposite way |
| Expert commentary ≠ verified fact | Speech claims are labelled verified, contradicted, unverifiable or opinion before they can enter evidence |

The system is designed to say "not enough evidence" when that is the honest answer. An analysis
ends in INVESTIGATE when a required layer is missing (for example, a fundamental-dependent
conclusion for a ticker without fundamentals) or when the evidence is contradictory (a laggard with
deteriorating fundamentals, or a stabilising KAMA under a bearish Supertrend). Low price coverage,
or four or more soft warnings, lead to ANALYSIS_UNSAFE. Future financial statements, look-ahead and
backtest leakage lead to HARD_BLOCK and ABORTED, with no explanation produced.

## 11. Limitations

1. **Regime shifts.** The periods 2020–2022 (negative real rates and currency shocks), 2023–2024
   (monetary tightening) and 2025–26 (including the March 2025 shock) are different regimes.
   Results are reported per period, and several effects do not carry over.
2. **Survivorship bias.** The universe and the peer pool reflect index membership in 2026.
3. **Short or changed histories.** Every ticker was checked (TRALT, formerly KOZAL, has a full
   history on Yahoo), and a minimum-history rule excludes short series from long-window tests.
4. **Shallow fundamentals.** There are about seven disclosure seasons for 14 tickers and no
   holdout, so Scenario 4 is exploratory. One comparative value could not be verified as text
   because of a broken PDF font. TOASO restated its 2025 comparatives beyond the CPI factor after
   a business combination, and four companies do not apply TMS 29.
5. **Small common window.** Variants A–D on the common window produce few trades, so their
   comparison is descriptive.
6. **Variant E** cannot be tested historically and is a forward preview only.
7. **Language model.** Temperature 0 does not give full determinism, and all results hold for one
   model at one thinking level. Rule-based states make conclusions reproducible; the wording of
   explanations is not.
8. **Freeze date.** 2026Q3 statements and forward outcomes for the last 20 sessions fall outside
   the data; events at the right edge are dropped, never filled with zeros.
9. **Measurement.** Nominal TRY under high inflation, Yahoo adjusted and opening prices, daily
   price limits and holiday closures all affect results, and cash earns 0% in the backtests.
10. **Speech layer.** It is demonstrated on a synthetic fixture only; no commentary enters
    committed evidence.
11. **News.** Only KAP disclosure metadata are used (no licensed news feed), and categories are
    rule-based.
12. **Post-hoc analyses.** The drift-adjusted checks for Scenarios 2 and 3 were added after the
    test window had been opened once; they are labelled post hoc and treated as exploratory.

## 12. Conclusion

The project shows that an LLM can be made a dependable part of a financial research workflow when
its role is limited to explanation and everything else is enforced around it. Across the four
research questions, the honest answer was usually modest. Sector catch-up exists on average but
depends on the regime. Calendar and reversal patterns largely disappear once inflation drift and
market movements are removed, and fundamental effects point in the expected direction without
statistical confirmation. None of the derived strategies beat the index after costs. The most
robust finding concerns the architecture rather than the market: tools, committed evidence,
rule-based states and human review together reduced invented numbers from 43.3% to 0.7% and
unsupported conclusions to zero, and made every analysis replayable. They also produced a system
that defaults to INVESTIGATE when the evidence is insufficient.

## References

1. Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and
   powerful approach to multiple testing. *Journal of the Royal Statistical Society, Series B*,
   57(1), 289–300.
2. Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American
   Statistical Association*, 89(428), 1303–1313.
3. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference.
   *Journal of the American Statistical Association*, 22(158), 209–212.
4. MacKinlay, A. C. (1997). Event studies in economics and finance. *Journal of Economic
   Literature*, 35(1), 13–39.
5. Kaufman, P. J. (2013). *Trading Systems and Methods* (5th ed.). Wiley. (KAMA definition.)
6. Public Disclosure Platform (KAP), Central Bank of the Republic of Türkiye (EVDS), Federal
   Reserve Bank of St. Louis (FRED) and Yahoo Finance, data accessed up to 16 October 2026.
7. Model Context Protocol specification, https://modelcontextprotocol.io.

## Appendix A. Reproducibility and Artifact Map

The offline test suite runs with `.venv/bin/pytest -q`; every report can be regenerated from the
scripts listed in the repository README. Data are frozen and hashed, every analysis records the
data versions it used, and logged analyses can be replayed from
`reports/data/decision_log_demo.sqlite`.

*Table 8. Where each part of this report is documented in the repository.*

| Topic | Repository location |
|---|---|
| Workers, tools and MCP server | `bist_harness/pipeline.py`, `bist_harness/tools/`, `bist_harness/mcp_server/` |
| Harness states and permissions | `bist_harness/harness/states.py` |
| Evidence, verifier and golden set | `bist_harness/evidence/` |
| Quality gate | `bist_harness/quality/gate.py` |
| Memory and replay | `bist_harness/memory/` |
| Pre-registered hypotheses | `config/hypotheses.yaml`, `logs/test_window_access.jsonl` |
| Scenario reports | `reports/scenario1_sector_catchup.md` to `reports/scenario4_fundamental_reaction.md` |
| Backtests | `reports/backtest_results.md` |
| Macro and news context | `reports/macro_context_integration.md` |
| Harness experiments | `reports/experiments/summary.md` |
| Decision log and replay | `reports/decision_log_replay_demo.md` |
| Data dictionary and fundamentals audit | `reports/data_dictionary.md`, `reports/fundamentals_audit.md` |
