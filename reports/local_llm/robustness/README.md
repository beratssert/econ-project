# Robustness check: question shapes not in the training templates

Three hand-written questions (not produced by the question generator) were asked to the
fine-tuned model on 2026-11-28 with `scripts/ask.py`; full traces are `R1.json`–`R3.json`.
All three plans were valid (no invalid tool calls, no dates after 2026-09-10, every quality check
planned), every answer passed the verifier on the first attempt and no number was invented.

| # | What is tested | Result | Problems found |
|---|---|---|---|
| R1 | Colloquial catch-up ("Bankalar son bir ayda nasıl gitti?") with four banks | WATCH; "son bir ay" read as 20 sessions; all four banks ranked, quality-checked, backtested | macro tool called four times (redundant); the stock's *mean* return on USD-up days is called a *median*; last sentence muddled |
| R2 | Other date format, rarely trained event (upper Bollinger touch), custom horizons 3 and 10 | INVESTIGATE; correct event, dates and horizons; 15 events, incomplete event excluded, few-events warning | one filler sentence about the quality check that says nothing |
| R3 | Two scenarios in one question (post-disclosure reaction + current technicals) | WATCH; statement part complete and correct | **did not call `calculate_indicators` and silently skipped the technical part**; listed all seven reports instead of the latest |

Conclusions: the model generalises to new wording, tickers, dates, event types and horizons
within one scenario. It is weak on questions that combine two scenarios (it answers one) and,
like any verifier-checked model, can attach a correct tool number to the wrong concept.
R4 (ticker outside the data) and R5 (target price with an October 2026 request) were not run.
