# Modes

`ask(question, mode=...)` and the MCP `ask` tool take a mode. `search` and `recall` take their own two modes. This page
says what each one does, when to use it, and what was measured.

## `ask` modes

| Mode | Status | What it does | Model calls per question |
|---|---|---|---|
| `fast` | Default, recommended | Hybrid retrieval over rounds and notes, expansion through the name index, the 30 notes ranked best for the question, one answer call. A second call only when the first answer names something missing. | about 1.1 |
| `fast-max` | Experimental | `fast` with the notes of the sessions it read plus 20 ranked notes. Costlier. | about 1.1, longer prompts |
| `deep` | Experimental | The OPM-R design: a reading step pins exact quotes, follows lookups, then answers. Slower. | about 3.5 to 4.6 |

Which one to use: `fast`. In the measurements below, `fast-max` was not better than `fast`, and `deep` was slower and
less accurate. They are kept because they are part of the research and may suit other data. Do not expect a gain from
them without testing on your own data.

The result of `ask` names what ran: `design` is `FAST-B`, `FAST-B-lex` or `OPM-R`, and `config` is `fast`, `fast-max`,
`fast-lex` or `deep`.

### Lexical fallback

If any session of the user has no write-time record yet (no model was configured when it was stored, it is still being
processed, or it failed), `ask(mode="fast")` and `ask(mode="fast-max")` run the lexical variant (FAST-B-lex) over the
whole history. It uses keyword and embedding retrieval and a name index built by lexical rules, with no notes. It is
chosen automatically, and `config` says `fast-lex`. Once `flush()` has finished (or the host has supplied notes), the
history is served by the full `fast` design. `ask` itself always needs a model, because a model writes the answer.

## `search` and `recall` modes

| Mode | What it does |
|---|---|
| `fast` (default) | The retrieval path of the fast design without the answer call: hybrid seeds, expansion through the name index, ranking. No model call. |
| `keyword` | Exact-word search, SQLite FTS5 BM25. No model call. |

`recall(query)` returns the quotes from `search` and the ranked notes from `search_notes` together. The library default
is `notes_limit=10`; the MCP `recall` tool defaults to `notes_limit=30`.

## What was measured

Every number below is one run, with one judge model (an LLM) grading with the benchmark's own prompts, so treat gaps of a
few points as noise. The full tables, confidence intervals and caveats are in [BENCHMARKS.md](BENCHMARKS.md), and the
result files are in [evaluation/results/](../evaluation/results/).

### With DeepSeek V4.1 Flash (research runs, freeze-v1)

DeepSeek V4.1 Flash writes the notes and answers. Accuracy in percent, primary judge. In the research reports the modes
are called OPM (= `fast`), OPM-max (= `fast-max`) and OPM-R (= `deep`).

| Benchmark | `fast` | `fast-max` | `deep` | RAG baseline |
|---|---|---|---|---|
| LongMemEval-S, held-out 350 | 90.9 [87.7, 93.7] | 90.3 [87.1, 93.1] | 82.3 [78.0, 86.3] | 72.0 |
| LoCoMo, conversations 4 to 10 (1,155 questions) | 87.7 [85.8, 89.5] | 88.4 [86.6, 90.2] | 82.0 [79.7, 84.2] | 75.7 |

Source: [evaluation/results/sota_freeze_v1/summary.md](../evaluation/results/sota_freeze_v1/summary.md). The difference between `fast` and `fast-max` is
within noise on both benchmarks (LongMemEval held-out 350: -0.6, 95% CI -2.3 to +1.1; LoCoMo: +0.7, CI -0.4 to +1.8).
`deep` is lower than `fast` on both, and costs about 3.9 to 4.6 model calls per question against about 1.1.

### With a small open model (Gemma 4 E4B on one L4 GPU)

The same 100 LongMemEval-S speed-test questions, one question at a time, one L4 GPU. Gemma 4 E4B writes the notes and
answers.

| Mode | Accuracy (95% CI) | p50 | p95 | Calls per question |
|---|---|---|---|---|
| RAG baseline | 64 [54, 73] | 4.5 s | 8.8 s | 1.00 |
| alpha-1 `fast` | 67 [58, 76] | 5.4 s | 11.8 s | 1.15 |
| **`fast`** | **76 [67, 84]** | 5.9 s | 12.7 s | 1.06 |
| `fast-max` | 71 [62, 79] | 6.0 s | 15.6 s | 1.08 |
| `deep` | 64 [55, 73] | 17.3 s | 38.9 s | 3.45 |

Source: [evaluation/results/gemma_l4_recheck/summary.md](../evaluation/results/gemma_l4_recheck/summary.md) and
[BENCHMARKS.md](BENCHMARKS.md). `fast` beat RAG by 12 points (95% CI +3 to +21) and the earlier `fast` design by 9
points (CI +1 to +17), at 1.3 times RAG's median latency. `fast-max` was not significantly better than the earlier
design and was not better than `fast`. `deep` matched RAG's accuracy at about 4 times the median latency.

With a small model the gap over RAG is smaller than with DeepSeek (+12 against +24 on these same 100 questions).

### The shipped package, all modes (DeepSeek V4.1 Flash, 300 LoCoMo questions)

The same 300 LoCoMo questions (conversations 4 to 10, a 300-question sample stratified by category, seed 0) run through the shipped package with DeepSeek
V4.1 Flash writing notes and answering, primary judge, 95% CI, one question at a time.

| Mode | Accuracy | Cross judge | Calls per question | Cost per question (list) | p50 | p95 |
|---|---|---|---|---|---|---|
| **`fast`** | **88.3 [84.7, 92.0]** | 89.3 | 1.08 | $0.000192 | 1.18 s | 2.61 s |
| `fast-max` | 86.7 [82.7, 90.3] | 87.7 | 1.08 | $0.000247 | 0.96 s | 2.35 s |
| `deep` | 80.0 [75.3, 84.3] | 82.3 | 4.56 | $0.000363 | 4.06 s | 11.24 s |
| Lexical fallback (no model at write time) | 75.7 [70.7, 80.3] | 79.0 | 1.15 | $0.000125 | 0.76 s | 2.13 s |
| RAG baseline | 75.0 [70.0, 79.7] | 76.7 | 1.00 | $0.000096 | 0.72 s | 1.29 s |

Paired against `fast` on the same questions: `fast-max` -1.7 [-4.3, +0.7], not significant, at 1.3 times the cost; `deep`
-8.3 [-12.3, -4.3], significant; the lexical fallback -12.7 [-17.0, -8.7], significant, and it is level with RAG (+0.7
[-2.0, +3.3]). `fast-max` and `deep` match the research harness on the same ids within noise (-2.3 [-5.3, +0.3] and -1.0
[-3.7, +1.7]). Two cautions: these three rows ran while the model endpoint was rate-limiting and were re-run with
backoff, so the latencies of all three are approximate, and their calls logs hold repeated write calls from the re-runs (one clean
write of the history is about 1.02 calls per session for `fast-max` and 1.01 for `deep`). Details:
[BENCHMARKS.md](BENCHMARKS.md) and [evaluation/results/product_scorecard/](../evaluation/results/product_scorecard/PRODUCT_SCORECARD.md).

### Not measured yet

- `fast-max`, `deep` and the lexical fallback on LongMemEval or BEAM with the shipped package. They were measured on
  LoCoMo only (above); the LongMemEval and BEAM numbers for `fast-max` and `deep` come from the research runs.

## Choosing

- Use `fast` unless you have a reason not to.
- If you work in Claude Code, you may not need `ask` at all: recall returns quotes and notes, and the host model
  answers.
- Use `search(mode="keyword")` when you know the exact words you want.
