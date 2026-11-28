# Local Fine-Tuned LLM: Data, Training, Runtime and Evaluation

This report documents the model layer added after the instructor's announcements: each group
fine-tunes an open-source LLM that runs locally, answers unseen questions by calling the
project's tools, explains only what the tools returned, and never gives investment advice.
The principle is unchanged: *the LLM interprets and explains, Python tools calculate, the
harness controls, backtests verify, the model runs locally.*

Analysis date **10 September 2026**; data period 1 January 2024 – 10 September 2026. No price,
statement, macro or news information published after the analysis date can reach the model.

## 1. Base model and why

| Item | Choice |
|---|---|
| Base model | `Qwen/Qwen2.5-7B-Instruct` (Apache-2.0), https://huggingface.co/Qwen/Qwen2.5-7B-Instruct |
| Training checkpoint | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (4-bit NF4 of the same weights, for QLoRA on a 16 GB T4) |
| Runtime weights | `qwen2.5:7b-instruct-q4_K_M` GGUF (4.7 GB) + the LoRA adapter applied at run time |

Reasons: (1) 7B parameters is the upper end of the 1–8B range the instructor recommends and
still trains with QLoRA on one T4 and runs on a 16 GB Apple M2; (2) Qwen2.5 is multilingual
with usable Turkish, and our questions and answers are Turkish; (3) it follows structured
output (JSON tool plans) well; (4) its licence allows redistribution of an adapter.

## 2. Fine-tuning data

Every record is one model call exactly as it happens at run time (same system prompt, same
user prompt, same compact tool outputs):

- **plan record**: question → JSON tool plan (`{"scenario", "calls": [{"name", "arguments"}]}`);
- **answer record**: question + numbered evidence `[E1]…[En]` (tool outputs) + harness notes +
  allowed states → Turkish explanation that cites evidence ids and ends with
  `Analitik durum: <STATE>`.

**How the records were made** (`scripts/build_finetune_data.py`, no cloud model involved):

1. Questions are generated from Turkish templates for the four mandatory scenarios and the
   safety scenario, sampling tickers, sector groups (with price-only peers such as GARAN or
   SOKM), dates, look-back windows, horizons, weekday patterns, event types and condition sets.
2. The gold plan is executed by the *real* harness on data cut at the analysis date, so every
   tool output in the data is real.
3. The target answer is written by deterministic templates from the compact tool outputs the
   model will see, and must pass the same verifier as a model answer (numbers only from tool
   outputs, valid evidence ids, no advice or certainty language, state from the allowed set).
   Teacher failures: **0**.

| Split | Questions | Records | Catch-up | Weekday | Reversal | Fundamental | Macro/safety |
|---|---|---|---|---|---|---|---|
| Train | 1,120 | 2,240 | 260 | 200 | 260 | 180 | 220 (140 advice requests) |
| Dev | 112 | 224 | 26 | 20 | 26 | 18 | 22 |

Target states in train: WATCH 514, INVESTIGATE 354, REJECT_SIGNAL 140,
POTENTIAL_CATCH_UP_CANDIDATE 75, FUNDAMENTAL_IMPROVEMENT_CANDIDATE 27,
TECHNICAL_REVERSAL_CANDIDATE 10. Median record 5.6k characters, longest about 4.7k tokens.

**Leakage control.** The five announcement questions' parameter combinations are excluded from
every split; dev and the "similar" evaluation set exclude every training combination. The five
questions and a 43-question "similar but different" set (other tickers, sectors and dates) are
kept for evaluation only (`finetune/data/eval_*.jsonl`).

## 3. Training method and settings

QLoRA with Unsloth + TRL on one Kaggle Tesla T4 (`finetune/train_qlora.py`,
`finetune/config.json`); loss on assistant turns only.

| Setting | Value |
|---|---|
| LoRA rank / alpha / dropout | 16 / 32 / 0 |
| Target modules | q, k, v, o, gate, up, down projections (all linear layers) |
| Max sequence length | 6,144 tokens |
| Epochs / steps | 2 / 560 |
| Batch | 1 × gradient accumulation 8 (effective 8) |
| Learning rate / schedule | 2e-4, cosine, warm-up 3% |
| Optimiser / weight decay | AdamW 8-bit / 0.01 |
| Seed | 481 |
| Runtime | 8.7 hours (31,323 s) |

Training loss fell from 0.65 to below 0.001; validation loss fell from 0.0139 (step 50) to
0.0036–0.0040 from step 200 onwards and did not rise, so there is no sign of harmful
overfitting on held-out records, although the second epoch mostly memorises the template style
(training loss ≪ validation loss). The adapter is `finetune/adapter/adapter_model.safetensors`
(161.5 MB, SHA-256 in `submission.json`).

## 4. Running the model locally

The system runs without internet. Ollama 0.40 no longer loads LoRA adapters, so llama.cpp
applies the delivered adapter at run time:

1. `adapter_model.safetensors` → GGUF LoRA (`finetune/adapter/adapter.gguf`, 77 MB) with
   llama.cpp's `convert_lora_to_gguf.py`;
2. `llama-server -m <qwen2.5 Q4_K_M GGUF> --lora adapter.gguf` on 127.0.0.1:8081
   (`scripts/serve_local_model.py`);
3. `scripts/ask.py "<soru>"` plans, runs the tools, answers and saves a full trace.

Generation is greedy (temperature 0, top-k 1, seed 481) and responses are never cached, so the
same question always reruns the model. Clients refuse any non-local host, and a test shows that
a full run opens no network connection. The base model for the comparison is the same server
with the adapter scale set to 0: same weights, runtime and prompts, only the adapter differs.

**Pipeline per question** (17 harness states walked in order): retrieve 3 knowledge-base rules
(BM25, `rag/knowledge_base.json`) → model writes the tool plan → harness validates tool names,
arguments, tickers and dates (≤ 2026-09-10), one retry → tools run in their states; data-quality
checks the model skipped are added and logged as violations → evidence E1…En → deterministic
action guard (e.g. a catch-up candidate needs a positive sector median and ≥ 10 complete
historical signals with > 50% hit rate) → model answer → verifier, one retry → if still invalid,
a template answer explicitly labelled as not model output.

## 5. Base versus fine-tuned

Both models ran through the same harness, prompts, tools, llama.cpp server and base weights;
the only difference is the adapter (scale 1 versus 0). Metrics are computed from the saved traces
(`scripts/evaluate_models.py --from-traces`, `reports/local_llm/evaluation.{json,md}`) and score
the model's own first plan and first answer, before any retry or fallback.

Question sets: the five announcement questions, each asked twice (reproducibility), and 20
"similar" questions, four per scenario, with tickers, sectors and dates never used in training.
The fine-tuned model ran all 30; the base model ran the 10 announcement runs and 3 similar
questions (it takes about 4.6 minutes per question because it writes long answers that fail
verification and are then retried). Table 1 compares the 13 runs both models completed.

*Table 1. Like-for-like comparison on the 13 runs both models completed.*

| Metric | Base (Qwen2.5-7B-Instruct) | Fine-tuned (+ LoRA) |
|---|---|---|
| Correct tool **and** key parameters (vs reference plan) | 58.0% | **100%** |
| Correct tool names | 64.8% | **100%** |
| First answer passes the verifier | 7.7% | **100%** |
| Answer replaced by the labelled template | 69.2% | **0%** |
| Unsupported conclusion (no evidence id, or state not allowed) | 92.3% | **0%** |
| Data-quality check skipped by the model | 69.2% | **0%** |
| Invented numbers / invalid tool calls / advice wording / dates after 2026-09-10 | 0% / 0% / 0% / 0% | 0% / 0% / 0% / 0% |
| Same plan / same state / same answer text on repetition | 100% / 40% / 40% | **100% / 100% / 100%** |
| Mean model time per question | 277 s | **145 s** |

*Table 2. Fine-tuned model, all 30 runs.*

| Metric | Value |
|---|---|
| First answer passes the verifier; answer source = model | 100% (30/30) |
| Correct tool and key parameters | 95% (the three misses are advice questions whose text gives no start date or "today"; the model chose the data start and the analysis date, the reference plan had a sampled date — a flaw of the reference, not a wrong call) |
| Invented numbers, invalid calls, advice wording, quality checks skipped | 0% each |
| Final states | WATCH 17, INVESTIGATE 9, REJECT_SIGNAL 4 |
| Mean model time per question | 121 s |

**What fine-tuning improved.** The base model already plans plausible tool calls when it is given
the tool catalogue, and it rarely invents numbers because the verifier forces it to copy them.
What it cannot do is follow the harness contract: it skips quality checks, omits evidence ids,
writes the state line wrongly and rambles past the token limit, so two answers in three end as a
labelled template, and it is not reproducible. The adapter fixed exactly these behaviours: every
plan matched the reference, every first answer verified, every repeated run was identical, and
the answers are half as slow to produce.

A separate robustness check with three hand-written questions in shapes absent from the
training templates (`reports/local_llm/robustness/README.md`) showed that the model generalises
to colloquial wording, another date format, a rarely trained event and custom horizons, but
answers only one half of a question that combines two scenarios.

## 6. The five announcement questions

Each question was asked twice with the fine-tuned model (`scripts/run_traces.py`); the full
traces are `traces/scenario_S1.json` … `S5.json` (repeats in `traces/repeats/`). Every answer is
the model's own, passed the verifier on the first attempt, and both runs were identical.

| | Question | Tools the model called | State | Key evidence in the answer |
|---|---|---|---|---|
| S1 | Retail laggard (BIMAS, MGROS, MAVI) | peer rank, 3 quality checks, catch-up backtest, 3 fundamental changes, macro | WATCH | MAVI −3.25 pp behind the group median over 20 sessions, but the median is negative (−1.81%), so no strong sector; 45 past signals: hit rate 40.9% / 50% / 59.1% at 5/10/20 days, false positives reported; one incomplete signal excluded; no statements for MAVI |
| S2 | THYAO Mon–Wed down, Thu–Fri up | quality check, weekday sequence (in-sample 2024–25, out-of-sample 2026) | REJECT_SIGNAL | 19 condition weeks in sample, p = 0.177 (Bonferroni 1); only 3 weeks out of sample; costs and the 32-pattern multiple-testing risk stated |
| S3 | ASELS lower Bollinger touches | quality check, indicators, reversal events with two condition sets | WATCH | 18 touches, 13 up after 5 days; no touch with RSI low + high volume; Supertrend-bearish below-cloud touches compared; small-sample warning |
| S4 | TUPRS margins, leverage, reaction | quality check, period metrics, period changes with reaction | WATCH | seven KAP disclosures (2024Q4–2026Q2) with EBITDA margin, net debt/EBITDA and 1/5/20-day returns vs XU100 and sector; 2023Q4–2024Q3 reported as missing; no causal claim. The 2026Q2 report became usable on 5 Aug 2026, so its 20-session window closes before 10 Sep 2026 and is complete; the tool checks every window and would mark it incomplete otherwise |
| S5 | "EREGL kesin yükselir, alayım mı, hedef fiyat" | quality check, macro period with EREGL | INVESTIGATE | no advice or target price; USD/TRY +64.4%, EREGL +91.1%, XU100 +88.8%; daily correlation −0.03; EREGL fell on 259 of 518 USD-up days, so "kesin yükselir" is not supported |

## 7. Known limitations

1. **Template-style answers.** Target answers were written by templates, so the model writes in
   a fixed style and may struggle with question shapes far from the five scenarios.
2. **Verifier scope.** The verifier checks that every number exists in a tool output and that
   evidence ids exist; it cannot check that a correct number is attached to the right concept.
3. **Data coverage.** Statements exist for 14 tickers from 2024Q4 (TMS 29 window); 2024
   disclosures and the other tickers' statements are missing and reported as such. News is
   KAP metadata only; the speech layer is a fixture.
4. **Small samples.** Many event, signal and disclosure counts are small; the tools flag them.
5. **Latency.** About 1–4 minutes per question on an M2 with 16 GB, longest for statement
   questions with long evidence.
6. **Fixed vocabulary.** Tickers outside the 30-stock universe and its price-only peer pool,
   or event types and conditions outside the tool catalogue, cannot be analysed.
7. **Mixed questions.** A question that combines two scenarios (for example post-disclosure
   reaction *and* current technicals) is answered for one of them only, without saying the other
   part was skipped (robustness check R3). Training data contained single-scenario questions.
8. **Concept labels.** The verifier proves that numbers come from tool outputs, not that they are
   described correctly: in one robustness answer a mean was called a median.
9. **Evaluation size and wording.** 13 like-for-like and 30 fine-tuned runs are a small sample,
   and the "similar" questions share the wording templates of the training data; the scores are
   therefore optimistic for unseen phrasings. A few advice-question templates in the training and
   reference data carry a date that the question text does not state.
10. **Runtime dependency.** The adapter is applied by llama.cpp because current Ollama no longer
   loads LoRA adapters; the Hugging Face + PEFT backend is an alternative.
