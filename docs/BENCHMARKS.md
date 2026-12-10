# Benchmarks

What we measured, how, and what it does not show. Every number below is copied from a file in
[`evaluation/results/`](../evaluation/results/README.md) and links to it. Per-item labels are in the same folder, so each
number can be recomputed from ids and labels (the datasets themselves are not redistributed; see the folder's README).

Short version: on one cheap model, OPM's default `fast` mode scored 90.9% on LongMemEval-S held-out questions against 72.0%
for plain retrieval (RAG), and 87.7% on LoCoMo conversations 4 to 10 against 75.7% for RAG and 81.0% for mem0's
open-source SDK run under mem0's own protocol. On BEAM-1M it is ahead overall (65.2 vs 58.1) but worse than RAG at
abstention (63.6 vs 80.0). Read the caveats before quoting any of it.

## 1. Method

- **Answer model.** DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1017`, reasoning off, temperature 0, list price
  $0.045 / $0.27 per million input / output tokens) answered every question and wrote the write-time notes, for every system
  in a table, so each comparison is model-for-model. Two extra settings: Claude Haiku 5.5 answering (LongMemEval, section 2)
  with the same DeepSeek-written notes, and Gemma 4 E4B on one L4 GPU (section 6).
- **Judges.** Two LLM judges from different model families, with the benchmarks' official prompts: Qwen3.8 Flash is the
  primary judge and DeepSeek the cross-check. LongMemEval uses the `evaluate_qa.py` prompts; LoCoMo uses mem0's `ACCURACY_PROMPT`
  (the "J" score); BEAM uses the authors' per-rubric-item judge prompt (0 / 0.5 / 1, averaged) and their LLM-aligned
  Kendall-tau for event ordering. Each unique (question, answer) pair is judged once. The Gemma re-check used a single
  judge, Qwen3-30B-A3B, with LongMemEval's prompts.
- **One run per question.** No repeats; provider-side non-determinism is not measured.
- **Statistics.** 95% confidence intervals are percentile bootstraps with 10,000 resamples and seed 0. Paired contrasts use a
  paired bootstrap on the same items and an exact two-sided McNemar test on the discordant pairs. "Beats" means the paired CI
  excludes zero.
- **Splits.** The design was tuned on development data only (LongMemEval-S: 150 dev questions; LoCoMo: conversations 1 to
  3), then frozen (tag `freeze-v1`) before any test question was run. Tests are reported on all items and, separately, on
  the held-out part (LongMemEval: 350 questions that were never in a dev set; LoCoMo: conversations 4 to 10, 1,155
  questions). BEAM is test only. The LongMemEval held-out 350 is all 500 questions minus the 150 dev ids listed in
  [`evaluation/data/subsets/lme_dev_150_ids.txt`](../evaluation/data/subsets/lme_dev_150_ids.txt); filtering
  `longmemeval.labels.jsonl` by those ids reproduces the held-out rows (OPM 90.9, RAG 72.0 under the primary judge). The
  LoCoMo dev conversations are conv-26, conv-30 and conv-41 (see [`evaluation/data/README.md`](../evaluation/data/README.md)).
- **Names.** In the result files, OPM is `fast`, OPM-max is `fast-max` (experimental), OPM-R is `deep` (experimental),
  FAST-B is the first alpha's `fast`, and RAG is a plain hybrid top-10 retrieval baseline using the same embeddings and
  answer model.

Sources: [`sota_freeze_v1/summary.md`](../evaluation/results/sota_freeze_v1/summary.md),
[`final_report.json`](../evaluation/results/sota_freeze_v1/final_report.json).

## 2. Headline results (research harness, freeze-v1)

### LongMemEval-S (500 questions, 6 question types)

| System | Held-out 350, accuracy % [95% CI] | Cross judge | All 500, accuracy % [95% CI] | Cross judge | calls/q (all 500) | input tokens/q (all 500) |
|---|---|---|---|---|---|---|
| **OPM (`fast`)** | **90.9** [87.7, 93.7] | 91.1 | **90.2** [87.6, 92.6] | 91.0 | 1.13 | 8,451 |
| OPM-max (`fast-max`) | 90.3 [87.1, 93.1] | 90.6 | 90.4 [87.8, 93.0] | 91.0 | 1.13 | 9,069 |
| FAST-B (first alpha's `fast`) | 82.6 [78.6, 86.6] | 84.0 | 81.4 [78.0, 84.8] | 83.4 | 1.15 | 8,071 |
| OPM-R (`deep`) | 82.3 [78.0, 86.3] | 83.7 | 82.6 [79.2, 85.8] | 83.8 | 3.97 | 9,842 |
| RAG | 72.0 [67.1, 76.6] | 74.6 | 73.2 [69.2, 77.0] | 75.6 | 1.00 | 5,280 |

Paired: OPM minus RAG is +18.9 [+14.3, +23.4] on held-out 350 (72 / 6 discordant, McNemar p = 1.85e-15) and +17.0 [+13.4,
+20.6] on all 500 (93 / 8, p = 1.74e-19). OPM minus OPM-R: +8.6 [+4.6, +12.6] (held-out). OPM-max minus OPM: -0.6 [-2.3,
+1.1] (held-out), +0.2 [-1.2, +1.6] (all 500): no gain from the costlier mode. Full context was run only on the 100
speed-test questions: 67.0 [58.0, 76.0] (OPM there: 89.0 [82.0, 95.0]).
Source: [`summary.md`](../evaluation/results/sota_freeze_v1/summary.md) (sections "longmemeval"), labels in
[`longmemeval.labels.jsonl`](../evaluation/results/sota_freeze_v1/longmemeval.labels.jsonl) and
[`longmemeval_fc100.labels.jsonl`](../evaluation/results/sota_freeze_v1/longmemeval_fc100.labels.jsonl).

By question type (all 500): OPM 96.2 knowledge-update, 79.7 multi-session, 100.0 single-session-assistant, 80.0
single-session-preference, 98.6 single-session-user, 91.0 temporal-reasoning; RAG 93.6, 56.4, 98.2, 40.0, 92.9, 64.7.

### LongMemEval-S with Claude Haiku 5.5 answering (all 500; the notes were still written by DeepSeek)

| System | Accuracy % [95% CI] | Cross judge | input tokens/q | $/q (milli, list) |
|---|---|---|---|---|
| OPM @ Haiku 5.5 | 90.6 [88.0, 93.0] | 92.2 | 14,824 | 1.610 |
| RAG @ Haiku 5.5 | 78.2 [74.6, 81.8] | 79.4 | 8,239 | 0.889 |

OPM minus RAG with Haiku answering: +12.4 [+9.0, +16.0] (76 / 14 discordant). OPM@Haiku minus OPM@DeepSeek: +0.4 [-2.4,
+3.0]. Source: [`summary.md`](../evaluation/results/sota_freeze_v1/summary.md) ("Claude Haiku 5.5 answering"),
[`longmemeval_haiku.labels.jsonl`](../evaluation/results/sota_freeze_v1/longmemeval_haiku.labels.jsonl).

### LoCoMo (categories 1 to 4)

mem0 here is mem0's open-source SDK (version 2.2.1) run by us under mem0's own LoCoMo protocol with the same answer model,
endpoint and embedder and mem0's own answer prompt (short answers); it is not mem0's managed platform. Its rows were
judged by the same two judges as every other row. See caveats.

| System | Conv 4-10 (1,155, never used in tuning), accuracy % [95% CI] | Cross judge | All 1,540, accuracy % [95% CI] | Cross judge |
|---|---|---|---|---|
| **OPM (`fast`)** | **87.7** [85.8, 89.5] | 88.2 | **89.4** [87.8, 90.8] | 89.7 |
| OPM-max | 88.4 [86.6, 90.2] | 89.1 | 90.0 [88.4, 91.5] | 90.5 |
| FAST-B | 82.9 [80.6, 85.0] | 83.8 | 84.4 [82.5, 86.1] | 85.3 |
| OPM-R (`deep`) | 82.0 [79.7, 84.2] | 83.4 | 82.9 [81.0, 84.7] | 83.9 |
| mem0 OSS SDK (mem0 protocol) | 81.0 [78.8, 83.3] | 81.4 | 81.8 [79.9, 83.8] | 81.8 |
| Full context (mem0's RAG prompt) | 77.2 [74.8, 79.7] | 76.1 | 77.4 [75.3, 79.5] | 76.8 |
| RAG | 75.7 [73.2, 78.1] | 76.7 | 76.7 [74.5, 78.7] | 77.9 |
| mem0's best RAG setting (k = 2) | 50.0 [47.2, 52.9] | 50.0 | 49.2 [46.6, 51.7] | 49.3 |

Paired, conv 4-10: OPM minus mem0 is **+6.7 [+4.4, +8.9]** (129 / 52 discordant, p = 9.75e-09); OPM minus RAG +12.0 [+9.9,
+14.3] (164 / 25, p = 3e-26); OPM minus OPM-R +5.7 [+3.8, +7.6]. All 1,540: OPM minus mem0 +7.5 [+5.6, +9.4] (175 / 59).
By category (all 1,540): OPM 84.0 multi-hop, 90.7 temporal, 65.6 open-domain, 93.3 single-hop; mem0 70.2, 84.7, 61.5, 86.9;
RAG 55.7, 77.6, 38.5, 87.8.
Source: [`summary.md`](../evaluation/results/sota_freeze_v1/summary.md) ("locomo"), labels in
[`locomo.labels.jsonl`](../evaluation/results/sota_freeze_v1/locomo.labels.jsonl) and
[`locomo_rund_mem0_fc_ragk2.labels.jsonl`](../evaluation/results/sota_freeze_v1/locomo_rund_mem0_fc_ragk2.labels.jsonl).

### BEAM-1M (700 questions, 35 conversations of about 1M tokens, 10 abilities x 70)

| System | Score % [95% CI] | Cross judge | input tokens/q | calls/q |
|---|---|---|---|---|
| **OPM (`fast`)** | **65.2** [62.5, 68.0] | 65.5 | 15,269 | 1.26 |
| FAST-B | 62.2 [59.5, 65.1] | 64.3 | 36,742 | 1.30 |
| OPM-R (`deep`) | 61.9 [59.1, 64.7] | 61.7 | 42,094 | 7.41 |
| RAG | 58.1 [55.1, 61.0] | 58.1 | 9,871 | 1.00 |

OPM minus RAG +7.2 [+4.7, +9.7]. Per ability (OPM / RAG): abstention **63.6 / 80.0**, contradiction resolution 57.9 / 55.5,
event ordering 28.5 / 24.7, information extraction 76.5 / 59.2, instruction following 73.9 / 58.0, knowledge update 76.4 /
71.4, multi-session reasoning 71.8 / 58.9, preference following 85.2 / 67.3, summarization 58.2 / 47.1, temporal
reasoning 60.4 / 58.2.

**Abstention is a regression**: on the abstention questions OPM scores 63.6 against RAG's 80.0 (and 64.3 for FAST-B). A
post-hoc check of these rows (no new model calls, nothing tuned on them) found that OPM declines about as often as RAG
(a fixed decline pattern matches 56 vs 57 of 70 answers). On the 55 questions where both decline, the primary judge
scores OPM 17.3 points lower: OPM's declines are longer (51 vs 41 words) and name the related facts it found, and that
judge often scores those 0. By the cross judge, OPM − RAG on all 70 is −4.3 [−10.0, 0.0]. FAST-B, which does not use
answer prompt v2, shows the same pattern, so that prompt is not the cause. On 12 of 70 questions neither system
declines. Four abstention fixes (two prompts, two gated checks) were then tried on development data only; each cost
2.5–4.7 points on answerable questions, so none was adopted and none was run on held-out data. Temporal reasoning
(60.4 vs FAST-B's 67.1) and event ordering (below 30 for every system) are also weak. BEAM was test-only, so none of this
was tuned. No same-protocol mem0 run exists for BEAM. Source: [`summary.md`](../evaluation/results/sota_freeze_v1/summary.md)
("beam"), [`beam.labels.jsonl`](../evaluation/results/sota_freeze_v1/beam.labels.jsonl).

### Judge agreement

Primary versus cross judge: LongMemEval (OPM) 99.2% agreement, kappa 0.95; LoCoMo (all 8 systems) 95.8 to 97.7%, kappa 0.86 to
0.93; BEAM (score of at least 0.5 counted as pass) 90.9 to 93.3%, kappa 0.79 to 0.86. The cross judge is within 2.6 points
of the primary on every row of the research tables (the largest gap is the held-out 350 RAG row, 72.0 primary vs 74.6
cross), usually slightly higher. Table: [`summary.md`](../evaluation/results/sota_freeze_v1/summary.md)
("Judges: agreement and leniency").

## 3. Does the shipped package match the research harness?

The headline numbers come from a research harness. The same designs were re-run through the shipped `opmem` package (its
own drivers, DeepSeek V4.1 Flash, the same judges) on subsets, and filtered to the same question ids on the research side.

| Subset | Package `fast` [95% CI] | Research OPM, same ids [95% CI] | Package minus research (paired) | Package RAG | Research RAG, same ids |
|---|---|---|---|---|---|
| LoCoMo conv 4-10, 300 stratified questions | 88.3 [84.7, 92.0] | 88.3 [84.7, 92.0] | 0.0 [-3.0, +3.0], 10 / 10 discordant, p = 1 | 75.0 | 76.0 |
| LongMemEval-S speed-test 100 | 88.0 [81.0, 94.0] | 89.0 [83.0, 95.0] | -1.0 [-5.0, +3.0], 2 / 3, p = 1 | 66.0 | 65.0 |

Cross-judge accuracies are in the same files: package `fast` 89.3 on LoCoMo 300 and 88.0 on LongMemEval 100. The package
rows ran on a wheel whose code tree is `e35fd84e...`, which is the measured alpha-2 code (`c47d56ba...`) except for the MCP `recall`
default (see section 7). The release differs from `c47d56ba...` only in comments and docstrings (see CHANGELOG.md). Source: [`product_scorecard/PRODUCT_SCORECARD.md`](../evaluation/results/product_scorecard/PRODUCT_SCORECARD.md),
[`scorecard.json`](../evaluation/results/product_scorecard/scorecard.json), per-item files `items.*.jsonl` in that folder.

On the same 300 LoCoMo questions, package `fast` minus package RAG is +13.3 [+9.3, +17.3] (42 / 2, p = 1.13e-10), minus mem0
+8.3 [+3.7, +13.0] (38 / 13, p = 6.21e-04). On the LongMemEval 100, package `fast` minus package RAG is +22.0 [+14.0, +31.0]
(23 / 1, p = 2.98e-06). (CIs here were recomputed from labels and can differ by up to one point from the research
report's own CIs on subsets.)

### Claude Code host path (recall only)

When the model in an MCP host such as Claude Code answers from the `recall` tool and writes the notes itself, the library
makes no model calls. We measured it with Claude Haiku 5.5 as the host on the same 300 LoCoMo questions:

| Mode | Accuracy % [95% CI] | Cross judge | input tokens/q | library model calls |
|---|---|---|---|---|
| Host path, `recall` showing 30 notes (shipped default) | 86.0 [82.0, 89.7] | 86.7 | 4,748 | 0 |
| Host path, `recall` showing 10 notes | 81.0 [76.3, 85.3] | 83.3 | 3,518 | 0 |
| Package `fast` (DeepSeek, for reference; a different answer model) | 88.3 [84.7, 92.0] | 89.3 | 3,919 | 1.08 model calls/q |
| Package RAG (DeepSeek) | 75.0 [70.0, 79.7] | 76.7 | 1,934 | 1.00 |

30 versus 10 notes: +5.0 [+1.7, +8.7] under the primary judge (22 / 7, p = 0.0081) and +3.3 [0.0, +6.7] under the cross
judge (p = 0.087). Package `fast` minus the host path at 30 is +2.3 [-1.0, +5.7] (16 / 9 discordant, p = 0.23), and the host
path at 30 minus research OPM on the same ids is -2.3 [-6.0, +1.0] (11 / 18, p = 0.27): neither gap is significant, and the two
runs also use different answer models. Host path at 30 minus RAG is +11.0 [+7.0, +15.3] (39 / 6, p = 5.4e-07).
Source: [`product_scorecard/PRODUCT_SCORECARD.md`](../evaluation/results/product_scorecard/PRODUCT_SCORECARD.md).

## 4. Practical scorecard

Calls, tokens, dollars, latency, write cost and storage per mode. Package rows are measured on the shipped code;
research rows come from the research harness. "Not measured" means no rows exist for that cell; nothing is estimated.

### Package modes on the same 300 LoCoMo questions (DeepSeek V4.1 Flash)

| Mode | Accuracy % [95% CI], primary | Cross judge | Paired against package `fast` | Paired against package RAG | Paired against the research harness, same ids |
|---|---|---|---|---|---|
| `fast` | 88.3 [84.7, 92.0] | 89.3 | | +13.3 [+9.3, +17.3] (42 / 2) | OPM: 0.0 [-3.0, +3.0] (10 / 10) |
| `fast-max` | 86.7 [82.7, 90.3] | 87.7 | -1.7 [-4.3, +0.7] (5 / 10, p = 0.30) | +11.7 [+8.0, +15.7] (37 / 2) | OPM-max: -2.3 [-5.3, +0.3] (6 / 13, p = 0.17) |
| `deep` | 80.0 [75.3, 84.3] | 82.3 | **-8.3 [-12.3, -4.3]** (7 / 32, p = 7.0e-05) | +5.0 [+1.7, +8.3] (21 / 6) | OPM-R: -1.0 [-3.7, +1.7] (7 / 10, p = 0.63) |
| Lexical fallback (no model at write time) | 75.7 [70.7, 80.3] | 79.0 | **-12.7 [-17.0, -8.7]** (4 / 42, p = 5.1e-09) | +0.7 [-2.0, +3.3] (9 / 7, p = 0.80) | not applicable |
| RAG | 75.0 [70.0, 79.7] | 76.7 | | | research RAG 76.0 |

So on these questions `fast-max` is not more accurate than `fast` and costs more per question, `deep` is significantly less
accurate and several times slower than `fast` (table below), and the lexical fallback is at RAG's level.
Category accuracy (primary judge, multi-hop / temporal / open-domain / single-hop): `fast` 88.9 / 86.7 / 65.0 / 91.6;
`fast-max` 81.5 / 85.0 / 55.0 / 92.8; `deep` 72.2 / 78.3 / 45.0 / 87.3; lexical 61.1 / 76.7 / 35.0 / 84.9; RAG 53.7 / 80.0 / 40.0 / 84.3.

These three rows ran while the pinned DeepSeek endpoint was rate-limiting. The first attempts errored on many items; the
re-runs retried rate-limit errors with backoff, using an earlier local version of the same rule: `RateLimitError` only, up to 6 retries, waits of 5, 10, 20, 40, 60 and 60 s, every attempt reserved, logged and charged, but without a `retry` tag in the calls log (see evaluation/README.md, "Rate limits"). The tables use the last successful row per question (300 rows, 0 errors). The latencies of all three rows
therefore may include backoff waits and are approximate. The re-runs also rewrote whole conversations once per group, so
their calls logs hold more write calls than sessions (`fast-max` 602 and `deep` 905 write calls for 202 sessions, including
calls that errored and were retried). The write column below is the calls-log figure as measured; one clean pass costs
1.020 (`fast-max`) and 1.010 (`deep`) calls per session. The whole package scorecard, judging included, cost $1.97.
Sources: [`product_scorecard/PRODUCT_SCORECARD.md`](../evaluation/results/product_scorecard/PRODUCT_SCORECARD.md), [`items.locomo.fast-max.jsonl`](../evaluation/results/product_scorecard/items.locomo.fast-max.jsonl),
[`items.locomo.deep.jsonl`](../evaluation/results/product_scorecard/items.locomo.deep.jsonl),
[`items.locomo.lexical.jsonl`](../evaluation/results/product_scorecard/items.locomo.lexical.jsonl).

### Cost, latency and writes

| Mode | Benchmark | calls/q | input tokens/q | output tokens/q | $/q at list price | p50 / p95 s | write calls per session | write $/session (list) | storage per 1K history tokens | source |
|---|---|---|---|---|---|---|---|---|---|---|
| `fast` | LoCoMo 300 | 1.08 | 3,919 | 59 | $0.000192 | 1.18 / 2.61 | 1.000 (202 / 202) | $0.000145 | 52.1 KB | package |
| `fast` | LongMemEval 100 | 1.15 | 8,476 | 77 | $0.000402 | 1.73 / 3.50 | 1.015 (4,791 / 4,719) | $0.000245 | 23.8 KB | package |
| RAG | LoCoMo 300 | 1.00 | 1,934 | 32 | $0.000096 | 0.72 / 1.29 | 0 | $0 | not measured | package |
| RAG | LongMemEval 100 | 1.00 | 5,208 | 47 | $0.000247 | 0.95 / 2.09 | 0 | $0 | not measured | package |
| Host path @30 | LoCoMo 300 | 1.00 (host model) | 4,748 | 387 | $0.000668 (Haiku list) | 2.17 / 4.14 | 1.000 (host model) | $0.000486 (Haiku list) | not measured | package, Haiku host |
| `fast-max` | LoCoMo 300 | 1.08 | 5,149 | 57 | $0.000247 | 0.96 / 2.35 | 2.980 from the calls log (602 / 202); one clean pass 1.020 | $0.000407 (log) | 52.2 KB | package |
| `deep` | LoCoMo 300 | 4.56 | 5,513 | 425 | $0.000363 | 4.06 / 11.24 | 4.480 from the calls log (905 / 202); one clean pass 1.010 | $0.000619 (log) | 52.2 KB | package |
| Lexical fallback | LoCoMo 300 | 1.15 | 2,521 | 44 | $0.000125 | 0.76 / 2.13 | 0 (no model at write time) | $0 | 34.7 KB | package |
| mem0 OSS SDK | LoCoMo 300 | 1.00 | 1,741 | 24 | $0.000085 | not measured | not measured | not measured | not measured | research, same ids |

The `(log)` write costs for `fast-max` and `deep` count the tokens of successful write calls only; the calls logs also hold
errored write attempts from the rate-limited re-runs (see the scorecard's disclosures).

Provider-reported cost (cache discounts included) is lower than list price for DeepSeek: LoCoMo `fast` $0.000170 per
question and $0.0261 to write all 202 sessions; LongMemEval `fast` $0.000210 per question. Writing takes one model call per
session (4.2 s per session on LongMemEval, 3.7 s on LoCoMo) and notes are searchable about that long after a session is added;
the raw rounds are searchable as soon as they are embedded. Storage is the SQLite file size per 1,000 history tokens
(chars / 4); the research harness measured raw text plus vectors, which is why it reports smaller figures (research OPM: 26.9
KB on LoCoMo, 11.6 KB on LongMemEval, against 16.1 and 8.4 KB for RAG).

Research harness (DeepSeek, uncached, concurrency 1; 50 LongMemEval held-out and 50 LoCoMo conv 4-10 questions):

| | RAG p50 / p95 | OPM p50 / p95 | OPM / RAG p50 | OPM / RAG p95 |
|---|---|---|---|---|
| LongMemEval | 1.02 s / 2.08 s | 1.08 s / 2.96 s | 1.06x | 1.42x |
| LoCoMo | 0.75 s / 1.25 s | 0.97 s / 2.23 s | 1.29x | 1.78x |

Cost per query at list price, OPM against RAG: 1.60x on LongMemEval ($0.000401 vs $0.000250), 1.98x on LoCoMo ($0.000192 vs
$0.000097) and 1.57x on BEAM-1M ($0.000757 vs $0.000482). `deep` costs 2.2 to 4.8x RAG and is 3 to 6x slower. p95 over 50
questions is a rough figure. Sources:
[`sota_freeze_v1/summary.md`](../evaluation/results/sota_freeze_v1/summary.md) ("Practical scorecard"),
[`product_scorecard/PRODUCT_SCORECARD.md`](../evaluation/results/product_scorecard/PRODUCT_SCORECARD.md),
[`product_scorecard/writes.jsonl`](../evaluation/results/product_scorecard/writes.jsonl).

## 5. Where it is weak

- **BEAM abstention**: 63.6 against RAG's 80.0 (section 2).
- **Event ordering** is below 30 on BEAM for every system tested; none of these designs keeps an explicit timeline.
- **LoCoMo open-domain (category 3)**: 65.6 for OPM, with only 96 questions in the category, so the interval is wide.
- **Imported history.** The MCP `remember` tool takes no timestamp and stores the time of the call. Write the date into the
  text when importing old conversations. The library's `Memory.add(timestamp=...)` accepts one.

## 6. Small open model: Gemma 4 E4B on one L4 GPU

The same 100 LongMemEval-S speed-test questions, one L4, concurrency 1, Gemma 4 E4B answering and writing notes, one judge
(Qwen3-30B-A3B, LongMemEval prompts), all systems in one container in a seeded order.

| System | Accuracy % [95% CI] | p50 s | p95 s | GPU-s / q | input tokens/q | calls/q |
|---|---|---|---|---|---|---|
| **`fast` (alpha 2)** | **76 [67, 84]** | 5.90 | 12.67 | 6.59 | 8,493 | 1.06 |
| `fast-max` | 71 [62, 79] | 5.96 | 15.57 | 6.97 | 9,372 | 1.08 |
| first alpha's `fast` | 67 [58, 76] | 5.37 | 11.80 | 6.11 | 8,611 | 1.15 |
| `deep` | 64 [55, 73] | 17.28 | 38.92 | 19.13 | 8,748 | 3.45 |
| RAG | 64 [54, 73] | 4.52 | 8.75 | 4.59 | 5,506 | 1.00 |

`fast` minus RAG: +12.0 [+3, +21], McNemar p = 0.017. `fast` minus the first alpha: +9.0 [+1, +17], p = 0.049. The gain
over RAG is half the +24 points DeepSeek shows on the same 100 questions (89 vs 65): smaller with a small model. `fast-max`
costs 1.52x RAG in GPU-seconds, over the 1.5x bar the project had set, and ships as an optional mode. Write path: 4,767 calls
for 4,719 sessions (4,725 session parts plus 42 parse re-asks). Source: [`gemma_l4_recheck/summary.md`](../evaluation/results/gemma_l4_recheck/summary.md),
[`scorecard.json`](../evaluation/results/gemma_l4_recheck/scorecard.json), [`labels.jsonl`](../evaluation/results/gemma_l4_recheck/labels.jsonl).

## 7. Caveats

- **One run per question** and **LLM judges.** The two judges agree on 96 to 99% of binary labels on LongMemEval and LoCoMo
  (kappa 0.86 to 0.96); a hand-read sample of borderline disagreements showed no tilt toward any system. The LoCoMo "J" metric
  is lenient on answer length and partial credit. Judge models are cheap commercial LLMs, not the benchmarks' original
  judges (for example GPT-4o), so absolute scores are not comparable with scores published under other judges.
- **Research harness versus package.** The headline numbers (section 2) come from the research harness; the package was
  re-run on subsets (section 3) and agrees to within 1 point there. The package was not re-run on all 500 or all 1,540
  questions with these judges, and `fast-max`, `deep` and the lexical fallback were run on package code on LoCoMo only (300 questions), not on LongMemEval or BEAM.
- **mem0.** The mem0 numbers are mem0's open-source SDK run by us under mem0's LoCoMo protocol with the same answer model
  and mem0's own answer prompt, not mem0's managed platform and not mem0's own reported numbers. Other memory systems were
  not run.
- **Vendor numbers.** Figures that vendors publish for LongMemEval and LoCoMo are self-reported under their own models,
  judges and protocols and are not comparable with these. We do not claim to beat them.
- **Dev / test disclosure.** Held-out 350 and all 500 are both reported: the 150 development questions were used to choose
  the design (10 ideas were tried on dev data, 3 were kept), and the ranking is the same on held-out and on all items. LoCoMo
  conversations 4 to 10 were never used in tuning; conversations 1 to 3 were.
- **Deviation: `recall` default of 30 notes.** The MCP `recall` default went from 10 to 30 notes after we saw the 10-versus-30
  result above on test-split LoCoMo questions. Only one alternative (10) was tried, and 30 is the number of ranked notes the
  frozen `fast` design already uses. Any claim about the host path's LoCoMo accuracy should say that its default was set after
  seeing results on those questions. The 300-question rows ran before the default changed, with an explicit `notes_limit`.
- **BEAM** is scored with the authors' rubric prompts by cheap judges instead of their GPT-4.1-mini, and the answer prompt asks
  for concise answers, which may undersell summarization and instruction following.
- **Full context** was run only on 100 LongMemEval questions (cost), and on LoCoMo through the mem0-protocol rows.
- **Scope.** Single-user local SQLite, no server. The write-time notes in these runs were written by a model in the library
  (DeepSeek, or Gemma on the L4); with host-written notes the library makes no model calls (section 3).
