# Small open model: Gemma 4 E4B on one L4 GPU (alpha-2 re-check)

One evaluation of alpha 2 against alpha 1 on the same 100 LongMemEval-S questions that the original speed test used.
Setup, the same as the speed test: one NVIDIA L4, Gemma 4 E4B (`google/gemma-4-E4B-it`) answering and writing the notes,
concurrency 1, prefix caching off, 10 warm-up questions on dev data, the same write-time notes and embeddings for every
system, Qwen3-30B-A3B-Instruct judge with LongMemEval's prompts. All five systems ran in the same container on every
question, in a seeded random order. Embeddings: `BAAI/bge-small-en-v1.5` on CPU. One run per question, one judge.

| System | Accuracy (95% CI) | p50 s | p95 s | GPU-s / q | Input tok / q | Calls / q |
|---|---|---|---|---|---|---|
| RAG | 64 [54, 73] | 4.52 | 8.75 | 4.59 | 5,506 | 1.00 |
| OPM-R (`deep`) | 64 [55, 73] | 17.28 | 38.92 | 19.13 | 8,748 | 3.45 |
| FAST-B B5 (alpha-1 `fast`) | 67 [58, 76] | 5.37 | 11.80 | 6.11 | 8,611 | 1.15 |
| **a2 (alpha-2 `fast`)** | **76 [67, 84]** | **5.90** | **12.67** | **6.59** | 8,493 | 1.06 |
| a2max (`fast-max`) | 71 [62, 79] | 5.96 | 15.57 | 6.97 | 9,372 | 1.08 |

Output tokens per question (from `scorecard.json`): RAG 87, `deep` 443, alpha-1 `fast` 107, alpha-2 `fast` 119, `fast-max` 123.

**Alpha-2 `fast` passes every speed-gate bar** (against RAG: +12.0 points, CI +3 to +21, McNemar p = 0.017; against
`deep`: +12.0; p50 1.31x, p95 1.45x, GPU-seconds 1.44x RAG) **and is better than alpha 1**: +9.0 points paired, CI +1 to
+17 (excludes 0), McNemar p = 0.049 (13 questions better, 4 worse). The scorecard gates (p50 at most 1.5x RAG, p95 at
most 2x, cost at most 2x with GPU-seconds as the cost proxy) all pass. The write path made 1.000 model calls per session
part (4,767 calls for 4,725 session parts, which is 4,719 sessions of which 6 long ones were split in two, plus 42
parse re-asks).

`fast-max` scored 71 (+4 points over alpha 1, CI -4 to +12, not significant) and fails the speed-gate cost bar (GPU-seconds
1.52x RAG, bar 1.5x); it passes the scorecard's 2x cost gate. It ships as an optional mode, documented as costlier and not
better than `fast` on this test.

**The size of the gain.** With DeepSeek V4.1 Flash writing the notes and answering, `fast` beats RAG by +24 points on
these same 100 questions (89 vs 65; see `../sota_freeze_v1/`). With Gemma 4 E4B the gap over RAG is +12 points
(76 vs 64): half as large, as expected with a small model, but positive on these 100 questions. Run-to-run variation:
alpha-1 `fast` scored 66 in the original speed test and 67 here; RAG 64 both times. No errors, no retries and no empty
answers in any system.

Files: `labels.jsonl` (id, system, config, label, latency, GPU-seconds, calls, tokens; the `split` field is `test` for the
100 scored questions; no text) and `scorecard.json` (the numbers above and every gate check).
