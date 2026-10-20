# Harness experiment results

Team: Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620

Model: `gemini-3.8-flash` · thinking level: `low` · repeats: 2 · questions: 10 · LLM cache: off

| version   |   numerical_hallucination_rate |   invalid_tool_call_rate |   unsupported_conclusion_rate |   evidence_completeness |   backtest_correctness |   tool_calls |   llm_calls |   latency_s |   tokens |   runs |   reproducibility |
|:----------|-------------------------------:|-------------------------:|------------------------------:|------------------------:|-----------------------:|-------------:|------------:|------------:|---------:|-------:|------------------:|
| A         |                          0.433 |                  nan     |                          0.1  |                    0.58 |                    nan |          0   |         1   |       3.922 |   2197.4 |     20 |              1    |
| B         |                          0.014 |                    0     |                          0.4  |                    0.44 |                    nan |          5.7 |         3.2 |       8.863 |  11606.6 |     20 |              0.95 |
| C         |                          0.107 |                    0.004 |                          0.25 |                    0.62 |                      1 |         37.5 |        13   |      41.054 |  12435.3 |     20 |              0.9  |
| D         |                          0.007 |                    0.004 |                          0    |                    0.62 |                      1 |         37.5 |        13   |      41.022 |   6541   |     20 |              1    |
| E         |                          0.007 |                    0.004 |                          0    |                    0.62 |                      1 |         37.5 |        13   |      40.699 |   6541   |     20 |              1    |

Educational research output; not investment advice.
## Interpretation

| Version | Agreement with the deterministic reference state | Conclusions (20 runs) |
|---|---|---|
| A Raw LLM | 0% | ANALYSIS_UNSAFE 6, INVESTIGATE 6, WATCH 6, TECHNICAL_REVERSAL_CANDIDATE 2 |
| B LLM + tools | 10% | POTENTIAL_CATCH_UP_CANDIDATE 8, REJECT_SIGNAL 7, WATCH 5 |
| C + stateful harness | 30% | WATCH 12, POTENTIAL_CATCH_UP 3, REJECT 2, TECHNICAL_REVERSAL 2, HOLD 1 |
| D + evidence/gate | 60% | HOLD 8, INVESTIGATE 8, WATCH 4 |
| E + memory/review | 60% | same as D; human (policy) review: MODIFY 12, ACCEPT 8; replay identical 20/20 |

- **Numbers.** Given data as text, the raw LLM (A) wrote numbers that appear in no tool output
  in 43% of cases. With tools (B) this fell to 1.4%; with the harness but free conclusions (C)
  it was 10.7% (longer explanations over many raw outputs); with committed evidence and the
  verifier (D, E) 0.7%.
- **Conclusions.** A, B and C chose candidate states the evidence rules do not support in 10%,
  40% and 25% of runs; D and E never did, because the state is computed from committed evidence
  and the LLM only explains it.
- **Reproducibility is not correctness.** A was perfectly consistent across repeats (temperature
  0 and a fixed seed) yet never matched the evidence-based state. Free-form versions B and C
  were less consistent (95%, 90%).
- **Where D/E differ from the reference** (MPARK, AKSEN, ASELS, BIMAS) they return INVESTIGATE:
  the LLM's extra permitted tool calls added evidence that produced a contradiction or a gate
  warning, so the system became more cautious, never more aggressive.
- **Tools and states.** Invalid tool calls were rare once the schema published the allowed event
  types (0.4% for C-E, all rejected safely). The harness costs about 13 LLM calls and ~41 s per
  analysis versus 1 call and ~4 s for A; D/E use about half the tokens of C because
  explanations are restricted to committed evidence.
- Limits: 10 questions × 2 repeats, one model and thinking level; the policy reviewer stands in
  for a human in automated runs.
