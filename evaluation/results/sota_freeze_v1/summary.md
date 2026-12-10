# Research harness, freeze-v1: summary tables

Source: the research harness's final report and report text, copied with the same numbers and no edits to values.
Setup: DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1017`, reasoning off, temperature 0) answers and writes the
notes. Judges: Qwen3.8 Flash (primary) and DeepSeek (cross), the benchmarks' official prompts. One run per question.
95% CIs: bootstrap with 10,000 resamples, seed 0; paired contrasts by paired bootstrap and exact McNemar.
Product-mode names: OPM = `fast`, OPM-max = `fast-max`, OPM-R = `deep`, FAST-B = alpha-1 `fast`, RAG = the retrieval
baseline, RunD:mem0 = mem0's open-source SDK run under mem0's LoCoMo protocol with the same answer model. Per-item
labels are in the `*.labels.jsonl` files next to this one.


## Headline (report text)

**Headline.** One cheap model, DeepSeek V4.1 Flash ($0.045 / $0.27 per M tokens, reasoning off), did all the model
work. Judges were two cheap flagships from different families with the benchmarks' official prompts. The frozen OPM
design (tag `freeze-v1`) scored:

| Benchmark (test) | OPM | RAG | product FAST-B | OPM-R (deep) | Other |
|---|---|---|---|---|---|
| LongMemEval-S, all 500 | **90.2** [87.6, 92.6] | 73.2 | 81.4 | 82.6 | full context 67.0 (speed-test 100 only) |
| LongMemEval-S, held-out 350 | **90.9** [87.7, 93.7] | 72.0 | 82.6 | 82.3 | |
| LongMemEval-S, all 500, **Claude Haiku 5.5 answering** | **90.6** [88.0, 93.0] | 78.2 | | | |
| LoCoMo cat 1–4, all 1,540 | **89.4** [87.8, 90.8] | 76.7 | 84.4 | 82.9 | **mem0 81.8**, full context 77.4, mem0 RAG-k2 49.2 (mem0-protocol rows) |
| LoCoMo conv 4–10, 1,155 | **87.7** [85.8, 89.5] | 75.7 | 82.9 | 82.0 | mem0 81.0 |
| BEAM-1M, 700 (mean of 10 abilities) | **65.2** [62.5, 68.0] | 58.1 | 62.2 | 61.9 | |

Every OPM-vs-baseline difference above excludes zero (paired bootstrap 95% CI, exact McNemar; tables below). Cost at
list price: OPM is 1.6× RAG per query on LongMemEval and 1.98× on LoCoMo. Write cost is one model call per session
part. Latency: see the scorecard.

## Tables (final report)


### longmemeval — all 500

| System | n | Accuracy % [95% CI] (primary judge) | Cross judge % | Agree % / kappa | input tokens/q | $/q (milli, list) | calls/q | empty / errors |
|---|---|---|---|---|---|---|---|---|
| FAST-B | 500 | **81.4** [78.0, 84.8] | 83.4 | 98.0 / 0.93 | 8071 | 0.380 | 1.15 | 0 / 0 |
| FC | 100 | **67.0** [58.0, 76.0] | 69.0 | 96.0 / 0.91 | 111979 | 5.055 | 1.00 | 0 / 0 |
| OPM | 500 | **90.2** [87.6, 92.6] | 91.0 | 99.2 / 0.95 | 8451 | 0.401 | 1.13 | 0 / 0 |
| OPM-R | 500 | **82.6** [79.2, 85.8] | 83.8 | 98.8 / 0.96 | 9842 | 0.545 | 3.97 | 0 / 0 |
| OPM-max | 500 | **90.4** [87.8, 93.0] | 91.0 | 98.6 / 0.92 | 9069 | 0.429 | 1.13 | 0 / 0 |
| RAG | 500 | **73.2** [69.2, 77.0] | 75.6 | 97.6 / 0.94 | 5280 | 0.250 | 1.00 | 0 / 0 |
- OPM − RAG: +17.0 [+13.4, +20.6] n=500, 93/8 discordant, McNemar p=1.74e-19
- OPM − OPM-R: +7.6 [+4.4, +10.8] n=500, 54/16 discordant, McNemar p=5.85e-06
- OPM − FC: +22.0 [+12.0, +32.0] n=100, 26/4 discordant, McNemar p=5.95e-05
- OPM − FAST-B: +8.8 [+6.0, +11.8] n=500, 52/8 discordant, McNemar p=5.21e-09
- OPM-max − OPM: +0.2 [-1.2, +1.6] n=500, 7/6 discordant, McNemar p=1
- FAST-B − RAG: +8.2 [+5.2, +11.2] n=500, 52/11 discordant, McNemar p=1.67e-07

| System | knowledge-update (n=78) | multi-session (n=133) | single-session-assistant (n=56) | single-session-preference (n=30) | single-session-user (n=70) | temporal-reasoning (n=133) |
|---|---|---|---|---|---|---|
| FAST-B | 92.3 | 67.7 | 100.0 | 50.0 | 95.7 | 80.5 |
| FC | 87.5 | 53.8 | 90.9 | 16.7 | 85.7 | 59.3 |
| OPM | 96.2 | 79.7 | 100.0 | 80.0 | 98.6 | 91.0 |
| OPM-R | 96.2 | 69.2 | 100.0 | 46.7 | 95.7 | 82.0 |
| OPM-max | 94.9 | 78.2 | 100.0 | 90.0 | 97.1 | 92.5 |
| RAG | 93.6 | 56.4 | 98.2 | 40.0 | 92.9 | 64.7 |

### longmemeval — held-out 350

| System | n | Accuracy % [95% CI] (primary judge) | Cross judge % | Agree % / kappa | input tokens/q | $/q (milli, list) | calls/q | empty / errors |
|---|---|---|---|---|---|---|---|---|
| FAST-B | 350 | **82.6** [78.6, 86.6] | 84.0 | 98.6 / 0.95 | 8158 | 0.384 | 1.16 | 0 / 0 |
| FC | 100 | **67.0** [58.0, 76.0] | 69.0 | 96.0 / 0.91 | 111979 | 5.055 | 1.00 | 0 / 0 |
| OPM | 350 | **90.9** [87.7, 93.7] | 91.1 | 99.7 / 0.98 | 8549 | 0.406 | 1.14 | 0 / 0 |
| OPM-R | 350 | **82.3** [78.0, 86.3] | 83.7 | 98.6 / 0.95 | 9711 | 0.535 | 3.91 | 0 / 0 |
| OPM-max | 350 | **90.3** [87.1, 93.1] | 90.6 | 98.6 / 0.92 | 9130 | 0.432 | 1.14 | 0 / 0 |
| RAG | 350 | **72.0** [67.1, 76.6] | 74.6 | 97.4 / 0.93 | 5295 | 0.251 | 1.00 | 0 / 0 |
- OPM − RAG: +18.9 [+14.3, +23.4] n=350, 72/6 discordant, McNemar p=1.85e-15
- OPM − OPM-R: +8.6 [+4.6, +12.6] n=350, 41/11 discordant, McNemar p=3.59e-05
- OPM − FC: +22.0 [+12.0, +32.0] n=100, 26/4 discordant, McNemar p=5.95e-05
- OPM − FAST-B: +8.3 [+4.9, +11.7] n=350, 34/5 discordant, McNemar p=2.43e-06
- OPM-max − OPM: -0.6 [-2.3, +1.1] n=350, 4/6 discordant, McNemar p=0.754
- FAST-B − RAG: +10.6 [+6.9, +14.3] n=350, 42/5 discordant, McNemar p=2.46e-08

### longmemeval — speed-test 100

| System | n | Accuracy % [95% CI] (primary judge) | Cross judge % | Agree % / kappa | input tokens/q | $/q (milli, list) | calls/q | empty / errors |
|---|---|---|---|---|---|---|---|---|
| FAST-B | 100 | **77.0** [68.0, 85.0] | 78.0 | 99.0 / 0.97 | 8492 | 0.400 | 1.22 | 0 / 0 |
| FC | 100 | **67.0** [58.0, 76.0] | 69.0 | 96.0 / 0.91 | 111979 | 5.055 | 1.00 | 0 / 0 |
| OPM | 100 | **89.0** [82.0, 95.0] | 89.0 | 100.0 / 1.00 | 8628 | 0.410 | 1.17 | 0 / 0 |
| OPM-R | 100 | **81.0** [73.0, 88.0] | 83.0 | 98.0 / 0.93 | 9754 | 0.533 | 3.94 | 0 / 0 |
| OPM-max | 100 | **87.0** [80.0, 93.0] | 86.0 | 99.0 / 0.96 | 9307 | 0.440 | 1.17 | 0 / 0 |
| RAG | 100 | **65.0** [55.0, 74.0] | 66.0 | 99.0 / 0.98 | 5211 | 0.247 | 1.00 | 0 / 0 |
- OPM − RAG: +24.0 [+15.0, +34.0] n=100, 26/2 discordant, McNemar p=3.03e-06
- OPM − OPM-R: +8.0 [+0.0, +16.0] n=100, 12/4 discordant, McNemar p=0.0768
- OPM − FC: +22.0 [+12.0, +32.0] n=100, 26/4 discordant, McNemar p=5.95e-05
- OPM − FAST-B: +12.0 [+5.0, +19.0] n=100, 13/1 discordant, McNemar p=0.00183
- OPM-max − OPM: -2.0 [-6.0, +2.0] n=100, 1/3 discordant, McNemar p=0.625
- FAST-B − RAG: +12.0 [+5.0, +20.0] n=100, 14/2 discordant, McNemar p=0.00418

### locomo — all 1,540

| System | n | Accuracy % [95% CI] (primary judge) | Cross judge % | Agree % / kappa | input tokens/q | $/q (milli, list) | calls/q | empty / errors |
|---|---|---|---|---|---|---|---|---|
| FAST-B | 1540 | **84.4** [82.5, 86.1] | 85.3 | 96.6 / 0.87 | 4147 | 0.198 | 1.11 | 0 / 0 |
| OPM | 1540 | **89.4** [87.8, 90.8] | 89.7 | 97.3 / 0.86 | 3899 | 0.192 | 1.10 | 0 / 0 |
| OPM-R | 1540 | **82.9** [81.0, 84.7] | 83.9 | 97.7 / 0.92 | 5719 | 0.376 | 4.60 | 0 / 0 |
| OPM-max | 1540 | **90.0** [88.4, 91.5] | 90.5 | 97.5 / 0.86 | 5085 | 0.245 | 1.10 | 0 / 0 |
| RAG | 1540 | **76.7** [74.5, 78.7] | 77.9 | 97.7 / 0.93 | 1948 | 0.097 | 1.00 | 0 / 0 |
| RunD:FC | 1540 | **77.4** [75.3, 79.5] | 76.8 | 96.0 / 0.89 | 26088 | 1.176 | 1.00 | 0 / 0 |
| RunD:RAG-k2 | 1540 | **49.2** [46.6, 51.7] | 49.3 | 95.8 / 0.92 | 591 | 0.028 | 1.00 | 0 / 0 |
| RunD:mem0 | 1540 | **81.8** [79.9, 83.8] | 81.8 | 96.4 / 0.88 | 1751 | 0.085 | 1.00 | 0 / 0 |
- OPM − RAG: +12.7 [+10.6, +14.7] n=1540, 226/31 discordant, McNemar p=9.41e-38
- OPM − OPM-R: +6.4 [+4.7, +8.1] n=1540, 139/40 discordant, McNemar p=5.17e-14
- OPM − FAST-B: +5.0 [+3.5, +6.5] n=1540, 111/34 discordant, McNemar p=9.89e-11
- OPM − RunD:mem0: +7.5 [+5.6, +9.4] n=1540, 175/59 discordant, McNemar p=1.58e-14
- OPM − RunD:RAG-k2: +40.2 [+37.5, +42.9] n=1540, 651/32 discordant, McNemar p=4.79e-151
- OPM − RunD:FC: +11.9 [+9.7, +14.2] n=1540, 262/78 discordant, McNemar p=2.18e-24
- OPM-max − OPM: +0.6 [-0.3, +1.6] n=1540, 33/23 discordant, McNemar p=0.229
- FAST-B − RAG: +7.7 [+5.8, +9.5] n=1540, 170/52 discordant, McNemar p=8.12e-16

| System | cat1 (n=282) | cat2 (n=321) | cat3 (n=96) | cat4 (n=841) |
|---|---|---|---|---|
| FAST-B | 72.0 | 85.7 | 50.0 | 91.9 |
| OPM | 84.0 | 90.7 | 65.6 | 93.3 |
| OPM-R | 72.3 | 81.6 | 52.1 | 90.5 |
| OPM-max | 83.7 | 90.7 | 72.9 | 93.8 |
| RAG | 55.7 | 77.6 | 38.5 | 87.8 |
| RunD:FC | 77.3 | 53.0 | 61.5 | 88.6 |
| RunD:RAG-k2 | 36.5 | 30.5 | 40.6 | 61.5 |
| RunD:mem0 | 70.2 | 84.7 | 61.5 | 86.9 |

### locomo — conv 4-10 (1,155)

| System | n | Accuracy % [95% CI] (primary judge) | Cross judge % | Agree % / kappa | input tokens/q | $/q (milli, list) | calls/q | empty / errors |
|---|---|---|---|---|---|---|---|---|
| FAST-B | 1155 | **82.9** [80.6, 85.0] | 83.8 | 96.8 / 0.88 | 4149 | 0.198 | 1.12 | 0 / 0 |
| OPM | 1155 | **87.7** [85.8, 89.5] | 88.2 | 97.1 / 0.86 | 3926 | 0.194 | 1.11 | 0 / 0 |
| OPM-R | 1155 | **82.0** [79.7, 84.2] | 83.4 | 97.4 / 0.91 | 5718 | 0.376 | 4.64 | 0 / 0 |
| OPM-max | 1155 | **88.4** [86.6, 90.2] | 89.1 | 97.4 / 0.87 | 5119 | 0.247 | 1.11 | 0 / 0 |
| RAG | 1155 | **75.7** [73.2, 78.1] | 76.7 | 97.7 / 0.94 | 1934 | 0.096 | 1.00 | 0 / 0 |
| RunD:FC | 1155 | **77.2** [74.8, 79.7] | 76.1 | 96.3 / 0.90 | 27168 | 1.225 | 1.00 | 0 / 0 |
| RunD:RAG-k2 | 1155 | **50.0** [47.2, 52.9] | 50.0 | 95.9 / 0.92 | 592 | 0.029 | 1.00 | 0 / 0 |
| RunD:mem0 | 1155 | **81.0** [78.8, 83.3] | 81.4 | 96.2 / 0.88 | 1737 | 0.085 | 1.00 | 0 / 0 |
- OPM − RAG: +12.0 [+9.9, +14.3] n=1155, 164/25 discordant, McNemar p=3e-26
- OPM − OPM-R: +5.7 [+3.8, +7.6] n=1155, 98/32 discordant, McNemar p=5.61e-09
- OPM − FAST-B: +4.8 [+3.1, +6.7] n=1155, 83/27 discordant, McNemar p=8.31e-08
- OPM − RunD:mem0: +6.7 [+4.4, +8.9] n=1155, 129/52 discordant, McNemar p=9.75e-09
- OPM − RunD:RAG-k2: +37.7 [+34.5, +40.7] n=1155, 462/27 discordant, McNemar p=2.4e-103
- OPM − RunD:FC: +10.5 [+7.9, +13.2] n=1155, 186/65 discordant, McNemar p=1.08e-14
- OPM-max − OPM: +0.7 [-0.4, +1.8] n=1155, 26/18 discordant, McNemar p=0.291
- FAST-B − RAG: +7.2 [+5.1, +9.4] n=1155, 124/41 discordant, McNemar p=6.8e-11

### beam — all 700

| System | n | Accuracy % [95% CI] (primary judge) | Cross judge % | Agree % / kappa | input tokens/q | $/q (milli, list) | calls/q | empty / errors |
|---|---|---|---|---|---|---|---|---|
| FAST-B | 700 | **62.2** [59.5, 65.1] | 64.3 | 91.6 / 0.81 | 36742 | 1.712 | 1.30 | 0 / 0 |
| OPM | 700 | **65.2** [62.5, 68.0] | 65.5 | 90.9 / 0.79 | 15269 | 0.757 | 1.26 | 0 / 0 |
| OPM-R | 700 | **61.9** [59.1, 64.7] | 61.7 | 92.3 / 0.83 | 42094 | 2.330 | 7.41 | 0 / 0 |
| RAG | 700 | **58.1** [55.1, 61.0] | 58.1 | 93.3 / 0.86 | 9871 | 0.482 | 1.00 | 0 / 0 |
- OPM − RAG: +7.2 [+4.7, +9.7] n=700
- OPM − OPM-R: +3.3 [+0.9, +5.7] n=700
- OPM − FAST-B: +3.0 [+0.9, +5.1] n=700
- FAST-B − RAG: +4.2 [+1.7, +6.6] n=700

| System | abstention (n=70) | contradiction_resolution (n=70) | event_ordering (n=70) | information_extraction (n=70) | instruction_following (n=70) | knowledge_update (n=70) | multi_session_reasoning (n=70) | preference_following (n=70) | summarization (n=70) | temporal_reasoning (n=70) |
|---|---|---|---|---|---|---|---|---|---|---|
| FAST-B | 64.3 | 52.5 | 27.9 | 70.4 | 67.6 | 73.6 | 64.7 | 73.5 | 60.8 | 67.1 |
| OPM | 63.6 | 57.9 | 28.5 | 76.5 | 73.9 | 76.4 | 71.8 | 85.2 | 58.2 | 60.4 |
| OPM-R | 65.0 | 58.4 | 27.0 | 73.7 | 65.2 | 72.1 | 63.8 | 76.1 | 58.1 | 59.8 |
| RAG | 80.0 | 55.5 | 24.7 | 59.2 | 58.0 | 71.4 | 58.9 | 67.3 | 47.1 | 58.2 |

## Judges: agreement and leniency

| Run | Agreement primary vs cross (%) | Cohen's kappa | Cross − primary (pts) |
|---|---|---|---|
| LongMemEval test (OPM) | 99.2 | 0.95 | +0.8 |
| LongMemEval test (all 5 systems) | 97.6–99.2 | 0.92–0.96 | +0.4 to +2.4 |
| LoCoMo test (all 8 systems) | 95.8–97.7 | 0.86–0.93 | −0.6 to +1.2 |
| BEAM (question score ≥ 0.5 counted as pass) | 90.9–93.3 | 0.79–0.86 | −0.2 to +2.1 |

## Claude Haiku 5.5 answering

| System | n | Accuracy % [95% CI] | Cross judge % | input tokens/q | $/q (milli, list) |
|---|---|---|---|---|---|
| **OPM @ Haiku 5.5** | 500 | **90.6** [88.0, 93.0] | 92.2 | 14,824 | 1.610 |
| RAG @ Haiku 5.5 | 500 | 78.2 [74.6, 81.8] | 79.4 | 8,239 | 0.889 |

- OPM@Haiku − RAG@Haiku is **+12.4 [+9.0, +16.0]** (76 / 14 discordant).
- OPM@Haiku − OPM@DeepSeek is +0.4 [−2.4, +3.0]: the design's accuracy holds across two model families.
- Held-out 350: OPM@Haiku 90.9, RAG@Haiku 78.9. Speed-test 100: OPM@Haiku 88.0, RAG@Haiku 75.0.
- Haiku's input token counts are higher than DeepSeek's for the same text (tokenizer). Haiku also took a second
  (MISSING) call on 30% of questions, against 13% for DeepSeek.

## Practical scorecard (frozen OPM vs RAG, same model)

Measured on the frozen design (`freeze-v1`), with the same answer model for both systems.

**Latency.** An uncached run (cache salt), concurrency 1, on 50 LongMemEval held-out and 50 LoCoMo conv 4–10
questions, with RAG / OPM / FAST-B in a seeded order per question. Total = question to final answer; search = until
the first answer call.

| | RAG p50 / p95 | OPM p50 / p95 | OPM ÷ RAG p50 (target ≤ 1.5) | OPM ÷ RAG p95 (target ≤ 2) | search p50 / p95 (OPM) |
|---|---|---|---|---|---|
| LongMemEval | 1.02 s / 2.08 s | 1.08 s / 2.96 s | **1.06×** ✓ | **1.42×** ✓ | 17 ms / 32 ms |
| LoCoMo | 0.75 s / 1.25 s | 0.97 s / 2.23 s | **1.29×** ✓ | **1.78×** ✓ | 12 ms / 15 ms |

(Product FAST-B in the same run: p50 0.94× / 1.05×, p95 2.21× / 1.72× RAG.) 8 of 300 rows reused a cached reply
inside the same run and are included; p95 over 50 questions is a rough figure.

**Cost per query** (list price × tokens; provider cache discounts ignored):

| | RAG | OPM | OPM ÷ RAG (target ≤ 2) | tokens added to the prompt vs RAG |
|---|---|---|---|---|
| LongMemEval (500) | $0.000250 | $0.000401 | **1.60×** ✓ | +3,171 |
| LoCoMo (1,540) | $0.000097 | $0.000192 | **1.98×** ✓ (at the limit) | +1,951 |
| BEAM-1M (700) | $0.000482 | $0.000757 | **1.57×** ✓ | +5,398 |

OPM-R costs 2.2–4.8× RAG and is 3–6× slower, so the fast design also replaces deep mode on cost.

**Write cost and time until searchable** (write-v2, DeepSeek V4.1 Flash, list price):

| | sessions | model calls per session | $ per 1,000 history tokens | write-call latency p50 / p95 |
|---|---|---|---|---|
| LongMemEval-S (all 500) | 23,854 | 1.0008 (re-ask on parse failure only) | $0.000112 | 4.8 s / 7.0 s |
| LoCoMo | 272 | 1.00 | $0.000192 | n/a (written before latency was logged) |
| BEAM-1M | 350 (~100K tokens each) | 21.6, i.e. one per ≤ 6K-token part | $0.000077 | 5.0 s / 7.2 s per part |

Target "at most one model call per session (part)": ✓. Rounds are searchable as soon as they are embedded (bge-small
on CPU); notes after their write call, about 5 s later. With host-written notes, notes are
searchable immediately and cost 0 library calls.

**Storage** (UTF-8 texts plus float32 bge-small vectors, as the product stores them), bytes per 1,000 history tokens:
LongMemEval 8.4 KB (RAG) → 11.6 KB (OPM, +38%); LoCoMo 16.1 → 26.9 KB; BEAM 6.0 → 7.7 KB.
