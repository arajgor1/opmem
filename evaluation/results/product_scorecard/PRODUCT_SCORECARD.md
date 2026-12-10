# OPM product scorecard (living file)

One row per mode, the same columns in every table. Every cell is tagged with its source:

- `DS-pkg`: DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1017`) answering and writing notes, run on the shipped package code (wheel code-tree `e35fd84e...`).
- `Haiku-host-pkg`: Claude Haiku 5.5 playing the Claude Code host that answers from the package's `recall` tool and writes the notes itself (0 library model calls).
- `DS-sota`: the research harness (freeze-v1), DeepSeek V4.1 Flash, on the same question ids (filtered from the research run files).
- `Gemma-L4`: Gemma 4 E4B on one L4 GPU, a re-check on the same 100 LongMemEval questions.
- `not measured yet`: no complete, judged rows exist for the cell. Nothing is estimated.

Judges for every `DS-*` and `Haiku-*` cell: Qwen3.8 Flash (primary) and DeepSeek (cross), official prompts (LoCoMo: the J prompt; LongMemEval: its evaluate_qa prompts). Gemma-L4 cells: Qwen3-30B (LongMemEval prompts), one judge.
Confidence intervals: 95% percentile bootstrap, 10,000 resamples, seed 0, items in the run file's order (the Gemma-L4 cells are copied from the re-check's own report, `gemma_l4_recheck/summary.md`). Paired contrasts: paired bootstrap on the common ids plus exact McNemar. Everything is one run per question.
Latency is end to end, one question at a time (concurrency 1), over every question of the subset. The p95 cell also shows the nearest-rank value (numpy `method="higher"`), because the linear-interpolation p95 is lower on 300 items. `$/q` is shown at list price (tokens times the list price per million tokens: DeepSeek $0.045 in / $0.27 out, Haiku $0.10 / $0.50) and as the cost the provider reported (cache discounts included; the Haiku host rows report the same).
Storage is the SQLite file size per 1,000 history tokens (chars/4) after writing; the research harness measured text plus vectors, so the two are not comparable (research OPM: 26.9 KB on LoCoMo, 11.6 KB on LongMemEval).

## Table 1. LoCoMo conversations 4-10, 300 stratified questions

| Mode | Benchmark / subset | Accuracy, primary judge, % [95% CI] (k/n) | Cross judge, % [95% CI] | calls/q | input tokens/q | output tokens/q | $/q | p50 s | p95 s | write calls/session | write $/session | storage per 1K history tokens | library model calls/q (host path) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fast | LoCoMo conv 4-10, 300 stratified questions | 88.3 [84.7, 92.0] (265/300) ‹DS-pkg› | 89.3 [85.7, 92.7] (268/300) ‹DS-pkg› | 1.08 ‹DS-pkg› | 3,919 ‹DS-pkg› | 59 ‹DS-pkg› | $0.000192 list; $0.000170 reported ‹DS-pkg› | 1.18 ‹DS-pkg› | 2.61 (nearest-rank 2.59) ‹DS-pkg› | 1.000 from the calls log (202/202); one clean pass 1.000 ‹DS-pkg› | $0.000145 list; $0.000129 reported (calls log) ‹DS-pkg› | 52.1 KB ‹DS-pkg› | n/a (library makes the calls) |
| fast-max | LoCoMo conv 4-10, 300 stratified questions | 86.7 [82.7, 90.3] (260/300) ‹DS-pkg› | 87.7 [83.7, 91.3] (263/300) ‹DS-pkg› | 1.08 ‹DS-pkg› | 5,149 ‹DS-pkg› | 57 ‹DS-pkg› | $0.000247 list; $0.000202 reported ‹DS-pkg› | 0.96 ‹DS-pkg› | 2.35 (nearest-rank 2.35) ‹DS-pkg› | 2.980 from the calls log (602/202); one clean pass 1.020 ‹DS-pkg› | $0.000407 list; $0.000359 reported (calls log) ‹DS-pkg› | 52.2 KB ‹DS-pkg› | n/a (library makes the calls) |
| deep | LoCoMo conv 4-10, 300 stratified questions | 80.0 [75.3, 84.3] (240/300) ‹DS-pkg› | 82.3 [78.0, 86.3] (247/300) ‹DS-pkg› | 4.56 ‹DS-pkg› | 5,513 ‹DS-pkg› | 425 ‹DS-pkg› | $0.000363 list; $0.000306 reported ‹DS-pkg› | 4.06 ‹DS-pkg› | 11.24 (nearest-rank 11.23) ‹DS-pkg› | 4.480 from the calls log (905/202); one clean pass 1.010 ‹DS-pkg› | $0.000619 list; $0.000536 reported (calls log) ‹DS-pkg› | 52.2 KB ‹DS-pkg› | n/a (library makes the calls) |
| lexical fallback (no model at write time) | LoCoMo conv 4-10, 300 stratified questions | 75.7 [70.7, 80.3] (227/300) ‹DS-pkg› | 79.0 [74.3, 83.3] (237/300) ‹DS-pkg› | 1.15 ‹DS-pkg› | 2,521 ‹DS-pkg› | 44 ‹DS-pkg› | $0.000125 list; $0.000091 reported ‹DS-pkg› | 0.76 ‹DS-pkg› | 2.13 (nearest-rank 2.12) ‹DS-pkg› | 0 (no write-time model) ‹DS-pkg› | $0 ‹DS-pkg› | 34.7 KB ‹DS-pkg› | n/a (library makes the calls) |
| Claude Code host path, recall only, notes_limit 30 (shipped default) | LoCoMo conv 4-10, 300 stratified questions | 86.0 [82.0, 89.7] (258/300) ‹Haiku-host-pkg› | 86.7 [82.7, 90.3] (260/300) ‹Haiku-host-pkg› | 1.00 ‹Haiku-host-pkg› | 4,748 ‹Haiku-host-pkg› | 387 ‹Haiku-host-pkg› | $0.000668 list; $0.000668 reported ‹Haiku-host-pkg› | 2.17 ‹Haiku-host-pkg› | 4.14 (nearest-rank 4.14) ‹Haiku-host-pkg› | 1.000 (host model) (202/202) ‹Haiku-host-pkg› | $0.000486 list; $0.000486 reported ‹Haiku-host-pkg› | not measured | 0.00 (sum 0) ‹Haiku-host-pkg› |
| Claude Code host path, recall only, notes_limit 10 | LoCoMo conv 4-10, 300 stratified questions | 81.0 [76.3, 85.3] (243/300) ‹Haiku-host-pkg› | 83.3 [79.0, 87.3] (250/300) ‹Haiku-host-pkg› | 1.00 ‹Haiku-host-pkg› | 3,518 ‹Haiku-host-pkg› | 381 ‹Haiku-host-pkg› | $0.000542 list; $0.000542 reported ‹Haiku-host-pkg› | 2.21 ‹Haiku-host-pkg› | 4.03 (nearest-rank 4.02) ‹Haiku-host-pkg› | 1.000 (host model) (202/202) ‹Haiku-host-pkg› | $0.000491 list; $0.000491 reported ‹Haiku-host-pkg› | not measured | 0.00 (sum 0) ‹Haiku-host-pkg› |
| RAG | LoCoMo conv 4-10, 300 stratified questions | 75.0 [70.0, 79.7] (225/300) ‹DS-pkg› | 76.7 [71.7, 81.3] (230/300) ‹DS-pkg› | 1.00 ‹DS-pkg› | 1,934 ‹DS-pkg› | 32 ‹DS-pkg› | $0.000096 list; $0.000023 reported ‹DS-pkg› | 0.72 ‹DS-pkg› | 1.29 (nearest-rank 1.29) ‹DS-pkg› | 0 (no write-time model) ‹DS-pkg› | $0 ‹DS-pkg› | not measured | n/a |
| mem0 (OSS SDK, mem0 protocol; RunD:mem0 rows) | LoCoMo conv 4-10, 300 stratified questions | 80.0 [75.3, 84.3] (240/300) ‹DS-sota› | 81.7 [77.3, 86.0] (245/300) ‹DS-sota› | 1.00 ‹DS-sota› | 1,741 ‹DS-sota› | 24 ‹DS-sota› | $0.000085 list ‹DS-sota› | not measured on these ids | not measured on these ids | not measured on these ids | not measured on these ids | not measured | not measured |
| reference: research OPM (not a product mode) | LoCoMo conv 4-10, 300 stratified questions | 88.3 [84.7, 92.0] (265/300) ‹DS-sota› | 88.7 [85.0, 92.3] (266/300) ‹DS-sota› | 1.13 ‹DS-sota› | 3,970 ‹DS-sota› | 61 ‹DS-sota› | $0.000195 list ‹DS-sota› | not measured on these ids | not measured on these ids | not measured on these ids | not measured on these ids | not measured | not measured |
| reference: research RAG | LoCoMo conv 4-10, 300 stratified questions | 76.0 [71.0, 80.7] (228/300) ‹DS-sota› | 77.3 [72.7, 82.0] (232/300) ‹DS-sota› | 1.00 ‹DS-sota› | 1,934 ‹DS-sota› | 32 ‹DS-sota› | $0.000096 list ‹DS-sota› | not measured on these ids | not measured on these ids | not measured on these ids | not measured on these ids | not measured | not measured |
| reference: research OPM-max | LoCoMo conv 4-10, 300 stratified questions | 89.0 [85.3, 92.3] (267/300) ‹DS-sota› | 89.7 [86.0, 93.0] (269/300) ‹DS-sota› | 1.12 ‹DS-sota› | 5,166 ‹DS-sota› | 59 ‹DS-sota› | $0.000248 list ‹DS-sota› | not measured on these ids | not measured on these ids | not measured on these ids | not measured on these ids | not measured | not measured |
| reference: research OPM-R | LoCoMo conv 4-10, 300 stratified questions | 81.0 [76.7, 85.3] (243/300) ‹DS-sota› | 82.3 [78.0, 86.7] (247/300) ‹DS-sota› | 4.51 ‹DS-sota› | 5,385 ‹DS-sota› | 399 ‹DS-sota› | $0.000350 list ‹DS-sota› | not measured on these ids | not measured on these ids | not measured on these ids | not measured on these ids | not measured | not measured |

Disclosures for the `fast-max`, `deep` and lexical-fallback rows:

1. These three rows ran while the pinned DeepSeek endpoint was rate-limiting. The first attempts errored on many items. The re-runs retried rate-limit errors with backoff, using an earlier local version of the same rule (`RateLimitError` only, up to 6 retries, waits of 5, 10, 20, 40, 60 and 60 s, every attempt reserved, logged and charged, but without a `retry` tag in the calls log). So the latencies of all three rows may include backoff waits and are approximate. The tables use the merged result: the last successful row per question, 300 rows, 0 errors.
2. The re-runs rewrote whole conversations once per group, so their calls logs hold more write calls than sessions (`fast-max` 602 and `deep` 905 write calls for 202 sessions, including calls that errored (rate-limit and server errors)). The write cells show write calls per session from the calls logs as measured; "one clean pass" is the same figure from each conversation's last write record (`fast-max` 1.020, `deep` 1.010), which is what one write of the history costs. `fast` and RAG were run once and match both ways. For these two rows the write-cost columns measure different things: the list-price figure counts the tokens of the successful write calls only, while the reported figure is what the provider charged for every write attempt, including errored attempts charged at their reservation (with those included, list would be $0.000476 for `fast-max` and $0.000718 for `deep` per session).
3. The whole package scorecard, judging included, cost $1.97 (OpenRouter account difference).

LoCoMo fast on these 300: 1.08 calls/q, 3,919 input tokens/q. Write cost: 202 calls for 202 sessions, $0.0261 reported in total (list price $0.0292).

Category accuracy (primary judge):

| Mode (LoCoMo 300, primary judge) | cat1 multi-hop (n=54) | cat2 temporal (n=60) | cat3 open-domain (n=20) | cat4 single-hop (n=166) |
|---|---|---|---|---|
| fast | 88.9 | 86.7 | 65.0 | 91.6 |
| fast-max | 81.5 | 85.0 | 55.0 | 92.8 |
| deep | 72.2 | 78.3 | 45.0 | 87.3 |
| lexical fallback | 61.1 | 76.7 | 35.0 | 84.9 |
| host path @30 | 83.3 | 81.7 | 55.0 | 92.2 |
| host path @10 | 64.8 | 78.3 | 45.0 | 91.6 |
| RAG | 53.7 | 80.0 | 40.0 | 84.3 |

### Paired contrasts on the same 300 ids

| Contrast (first minus second) | judge | difference, points [95% CI] | discordant (first only / second only) | exact McNemar p | n |
|---|---|---|---|---|---|
| package fast - package RAG | primary | +13.3 [+9.3, +17.3] | 42 / 2 | 1.13e-10 | 300 |
| package fast - package RAG | cross | +12.7 [+8.7, +16.7] | 40 / 2 | 4.11e-10 | 300 |
| package fast - research OPM | primary | +0.0 [-3.0, +3.0] | 10 / 10 | 1 | 300 |
| package fast - research OPM | cross | +0.7 [-2.0, +3.3] | 9 / 7 | 0.804 | 300 |
| package fast - mem0 OSS | primary | +8.3 [+3.7, +13.0] | 38 / 13 | 0.000621 | 300 |
| package fast - mem0 OSS | cross | +7.7 [+3.7, +12.0] | 32 / 9 | 0.000431 | 300 |
| package fast - host path @30 | primary | +2.3 [-1.0, +5.7] | 16 / 9 | 0.23 | 300 |
| package fast - host path @30 | cross | +2.7 [-1.0, +6.3] | 19 / 11 | 0.2 | 300 |
| lexical fallback - package fast | primary | -12.7 [-17.0, -8.7] | 4 / 42 | 5.1e-09 | 300 |
| lexical fallback - package fast | cross | -10.3 [-14.3, -6.7] | 4 / 35 | 3.35e-07 | 300 |
| lexical fallback - package RAG | primary | +0.7 [-2.0, +3.3] | 9 / 7 | 0.804 | 300 |
| lexical fallback - package RAG | cross | +2.3 [-0.3, +5.3] | 13 / 6 | 0.167 | 300 |
| package fast-max - package fast | primary | -1.7 [-4.3, +0.7] | 5 / 10 | 0.302 | 300 |
| package fast-max - package fast | cross | -1.7 [-4.3, +0.7] | 5 / 10 | 0.302 | 300 |
| package fast-max - package RAG | primary | +11.7 [+8.0, +15.7] | 37 / 2 | 2.84e-09 | 300 |
| package fast-max - package RAG | cross | +11.0 [+7.3, +14.7] | 34 / 1 | 2.1e-09 | 300 |
| package deep - package fast | primary | -8.3 [-12.3, -4.3] | 7 / 32 | 7.03e-05 | 300 |
| package deep - package fast | cross | -7.0 [-10.7, -3.3] | 6 / 27 | 0.000324 | 300 |
| package deep - package RAG | primary | +5.0 [+1.7, +8.3] | 21 / 6 | 0.00592 | 300 |
| package deep - package RAG | cross | +5.7 [+2.7, +9.0] | 20 / 3 | 0.000488 | 300 |
| package fast-max - research OPM-max | primary | -2.3 [-5.3, +0.3] | 6 / 13 | 0.167 | 300 |
| package fast-max - research OPM-max | cross | -2.0 [-4.7, +0.7] | 5 / 11 | 0.21 | 300 |
| package deep - research OPM-R | primary | -1.0 [-3.7, +1.7] | 7 / 10 | 0.629 | 300 |
| package deep - research OPM-R | cross | +0.0 [-2.3, +2.3] | 7 / 7 | 1 | 300 |
| package fast-max - research OPM | primary | -1.7 [-4.7, +1.3] | 9 / 14 | 0.405 | 300 |
| package fast-max - research OPM | cross | -1.0 [-4.0, +2.0] | 9 / 12 | 0.664 | 300 |
| host path @30 - host path @10 | primary | +5.0 [+1.7, +8.7] | 22 / 7 | 0.00813 | 300 |
| host path @30 - host path @10 | cross | +3.3 [+0.0, +6.7] | 19 / 9 | 0.0872 | 300 |
| host path @30 - package RAG | primary | +11.0 [+7.0, +15.3] | 39 / 6 | 5.42e-07 | 300 |
| host path @30 - package RAG | cross | +10.0 [+6.0, +14.3] | 37 / 7 | 5.3e-06 | 300 |
| host path @10 - package RAG | primary | +6.0 [+2.3, +9.7] | 26 / 8 | 0.00294 | 300 |
| host path @10 - package RAG | cross | +6.7 [+3.3, +10.3] | 26 / 6 | 0.000535 | 300 |
| host path @30 - research OPM | primary | -2.3 [-6.0, +1.0] | 11 / 18 | 0.265 | 300 |
| host path @30 - research OPM | cross | -2.0 [-5.3, +1.3] | 10 / 16 | 0.327 | 300 |
| research OPM - mem0 OSS | primary | +8.3 [+4.0, +12.7] | 36 / 11 | 0.000346 | 300 |
| research OPM - mem0 OSS | cross | +7.0 [+3.0, +11.3] | 31 / 10 | 0.00145 | 300 |
| research OPM - research RAG | primary | +12.3 [+8.0, +16.7] | 43 / 6 | 5.73e-08 | 300 |
| research OPM - research RAG | cross | +11.3 [+7.3, +15.3] | 38 / 4 | 5.65e-08 | 300 |
| host path @30 - mem0 OSS | primary | +6.0 [+1.7, +10.3] | 32 / 14 | 0.0114 | 300 |
| host path @30 - mem0 OSS | cross | +5.0 [+1.0, +9.0] | 26 / 11 | 0.0201 | 300 |

## Table 2. LongMemEval-S, the speed-test 100 questions

| Mode | Benchmark / subset | Accuracy, primary judge, % [95% CI] (k/n) | Cross judge, % [95% CI] | calls/q | input tokens/q | output tokens/q | $/q | p50 s | p95 s | write calls/session | write $/session | storage per 1K history tokens | library model calls/q (host path) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fast | LongMemEval-S speed-test 100 | 88.0 [81.0, 94.0] (88/100) ‹DS-pkg› | 88.0 [81.0, 94.0] (88/100) ‹DS-pkg› | 1.15 ‹DS-pkg› | 8,476 ‹DS-pkg› | 77 ‹DS-pkg› | $0.000402 list; $0.000210 reported ‹DS-pkg› | 1.73 ‹DS-pkg› | 3.50 (nearest-rank 3.50) ‹DS-pkg› | 1.015 (4,791/4,719) ‹DS-pkg› | $0.000245 list; $0.000160 reported ‹DS-pkg› | 23.8 KB ‹DS-pkg› | n/a (library makes the calls) |
| fast-max | LongMemEval-S speed-test 100 | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet |
| deep | LongMemEval-S speed-test 100 | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet |
| lexical fallback | LongMemEval-S speed-test 100 | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet |
| Claude Code host path, recall only (notes_limit 30 and 10) | LongMemEval-S speed-test 100 | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet |
| RAG | LongMemEval-S speed-test 100 | 66.0 [56.0, 75.0] (66/100) ‹DS-pkg› | 68.0 [59.0, 77.0] (68/100) ‹DS-pkg› | 1.00 ‹DS-pkg› | 5,208 ‹DS-pkg› | 47 ‹DS-pkg› | $0.000247 list; $0.000057 reported ‹DS-pkg› | 0.95 ‹DS-pkg› | 2.09 (nearest-rank 2.08) ‹DS-pkg› | 0 (no write-time model) ‹DS-pkg› | $0 ‹DS-pkg› | not measured | n/a |
| mem0 | LongMemEval-S speed-test 100 | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet |
| reference: research OPM (not a product mode) | LongMemEval-S speed-test 100 | 89.0 [82.0, 95.0] (89/100) ‹DS-sota› | 89.0 [82.0, 95.0] (89/100) ‹DS-sota› | 1.17 ‹DS-sota› | 8,628 ‹DS-sota› | 79 ‹DS-sota› | $0.000410 list ‹DS-sota› | not measured on these ids | not measured on these ids | not measured on these ids | not measured on these ids | not measured | not measured |
| reference: research RAG | LongMemEval-S speed-test 100 | 65.0 [55.0, 74.0] (65/100) ‹DS-sota› | 66.0 [57.0, 75.0] (66/100) ‹DS-sota› | 1.00 ‹DS-sota› | 5,211 ‹DS-sota› | 47 ‹DS-sota› | $0.000247 list ‹DS-sota› | not measured on these ids | not measured on these ids | not measured on these ids | not measured on these ids | not measured | not measured |

Write path on LongMemEval fast: 4,791 calls for 4,719 sessions (the extra calls are parse re-asks), 4.2 s of write time per session. `fast-max`, `deep`, the lexical fallback and the host path were run on LoCoMo only.

### Paired contrasts on the same 100 ids

| Contrast (first minus second) | judge | difference, points [95% CI] | discordant (first only / second only) | exact McNemar p | n |
|---|---|---|---|---|---|
| package fast - package RAG | primary | +22.0 [+14.0, +31.0] | 23 / 1 | 2.98e-06 | 100 |
| package fast - package RAG | cross | +20.0 [+12.0, +28.0] | 21 / 1 | 1.1e-05 | 100 |
| package fast - research OPM | primary | -1.0 [-5.0, +3.0] | 2 / 3 | 1 | 100 |
| package fast - research OPM | cross | -1.0 [-5.0, +3.0] | 2 / 3 | 1 | 100 |
| research OPM - research RAG | primary | +24.0 [+15.0, +33.0] | 26 / 2 | 3.03e-06 | 100 |
| research OPM - research RAG | cross | +23.0 [+14.0, +32.0] | 25 / 2 | 5.65e-06 | 100 |

## Table 3. Small open model: Gemma 4 E4B on one L4, LongMemEval-S speed-test 100

| Mode | Benchmark / subset | Accuracy, judge Qwen3-30B, % [95% CI] | Cross judge | calls/q | input tokens/q | output tokens/q | cost/q (GPU-seconds per question; no $ on a rented L4 here) | p50 s | p95 s | write calls/session | write $/session | storage per 1K history tokens | library model calls/q (host path) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fast (alpha-2) | LongMemEval-S speed-test 100 | 76 [67, 84] ‹Gemma-L4› | not measured | 1.06 ‹Gemma-L4› | 8,493 ‹Gemma-L4› | 119 ‹Gemma-L4› | 6.59 GPU-s ‹Gemma-L4› | 5.90 ‹Gemma-L4› | 12.67 ‹Gemma-L4› | ‹Gemma-L4› 1.010 (4,767 calls / 4,719 sessions; write path shared by all four designs) | not measured | not measured | n/a |
| fast-max | LongMemEval-S speed-test 100 | 71 [62, 79] ‹Gemma-L4› | not measured | 1.08 ‹Gemma-L4› | 9,372 ‹Gemma-L4› | 123 ‹Gemma-L4› | 6.97 GPU-s ‹Gemma-L4› | 5.96 ‹Gemma-L4› | 15.57 ‹Gemma-L4› | ‹Gemma-L4› 1.010 (4,767 calls / 4,719 sessions; write path shared by all four designs) | not measured | not measured | n/a |
| deep (OPM-R) | LongMemEval-S speed-test 100 | 64 [55, 73] ‹Gemma-L4› | not measured | 3.45 ‹Gemma-L4› | 8,748 ‹Gemma-L4› | 443 ‹Gemma-L4› | 19.13 GPU-s ‹Gemma-L4› | 17.28 ‹Gemma-L4› | 38.92 ‹Gemma-L4› | ‹Gemma-L4› 1.010 (4,767 calls / 4,719 sessions; write path shared by all four designs) | not measured | not measured | n/a |
| alpha-1 fast (FAST-B B5, reference) | LongMemEval-S speed-test 100 | 67 [58, 76] ‹Gemma-L4› | not measured | 1.15 ‹Gemma-L4› | 8,611 ‹Gemma-L4› | 107 ‹Gemma-L4› | 6.11 GPU-s ‹Gemma-L4› | 5.37 ‹Gemma-L4› | 11.80 ‹Gemma-L4› | ‹Gemma-L4› 1.010 (4,767 calls / 4,719 sessions; write path shared by all four designs) | not measured | not measured | n/a |
| RAG | LongMemEval-S speed-test 100 | 64 [54, 73] ‹Gemma-L4› | not measured | 1.00 ‹Gemma-L4› | 5,506 ‹Gemma-L4› | 87 ‹Gemma-L4› | 4.59 GPU-s ‹Gemma-L4› | 4.52 ‹Gemma-L4› | 8.75 ‹Gemma-L4› | not measured | not measured | not measured | n/a |
| fast-lex, host path, mem0 | LongMemEval-S speed-test 100 | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured |

Alpha-2 `fast` against RAG: +12.0 points, CI +3 to +21, exact McNemar p = 0.017. Against alpha-1 `fast`: +9.0 points paired, CI +1 to +17, p = 0.049. `fast-max` fails the 1.5x GPU-seconds speed-gate bar (1.52x RAG) and ships as an optional mode. Source: the Gemma 4 E4B re-check (`../gemma_l4_recheck/`).

## Caveats

- **Host path at notes_limit 30 (deviation).** The MCP `recall` default went from 10 to 30 after the 10-vs-30 measurement on these same LoCoMo test questions (host path 81.0 to 86.0, paired +5.0 [+1.7, +8.7] under the primary judge; +3.3 [0.0, +6.7], p = 0.087, under the cross judge). Only one other value was tried. 30 is the frozen `fast` design's own note count, and the top of the tool's range. Any claim about the host path's LoCoMo accuracy must say its default was set after seeing results on these questions. See docs/BENCHMARKS.md section 7, "Deviation: `recall` default of 30 notes".
- **Code tree.** All package rows ran on a wheel with code-tree `e35fd84e...`, which is the released code (`c47d56ba...`) except for the MCP `recall` default (10 instead of 30). `fast`, `deep`, `fast-max`, RAG and the lexical fallback do not use the MCP default. The host path @10 row is exactly what the earlier build did; the @30 row passed `notes_limit=30` explicitly, which returns what the new default returns.
- **One run per question; LLM judges.** Primary and cross judges agree on most labels; the cross-judge column is a robustness check, not an independent truth.
- **Subsets.** 300 LoCoMo questions (a sample stratified by question category, seed 0, from the 1,155 questions of conversations 4-10) and the 100 LongMemEval speed-test questions are small: CIs are wide. The research-harness rows are filtered to the same ids; the research CIs on the subsets were recomputed here (they can differ by up to 1 point from the research report's own subset CIs because bootstrap resampling follows a different item order).
- **mem0** is mem0's open-source SDK, run by this project under mem0's own LoCoMo protocol with the same answer model and its own answer prompt (short answers), not mem0's managed platform. Its rows come from the research run, not the package run.
- **Error rows.** None of the rows in the tables has an error row after retries: the last successful row per question is used (LongMemEval RAG's first run had one rate-limit error; its retry replaced it; the `fast-max`, `deep` and lexical rows needed many retries, see the disclosures).
