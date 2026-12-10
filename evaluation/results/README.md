# Evaluation results

Every number in the repository's documentation traces to a file in this folder. The folder holds per-item judge labels and
numeric metrics only.

## Redistribution policy

LongMemEval is MIT licensed, LoCoMo is CC BY-NC 4.0 and BEAM's data is CC BY-SA 4.0. We therefore ship **no dataset text**
for any of them: no questions, gold answers, conversations, evidence, notes, quotes or model predictions. A per-item file
holds an item id, the system or mode, the judge labels (or BEAM rubric scores), the question category, and numeric metrics
(calls, tokens, latency, dollars). To reproduce a row, download the dataset yourself (see `../data/`) and match on the ids.

Attribution: the item ids and question categories come from LongMemEval (Wu et al., 2024; MIT,
https://github.com/xiaowu0162/LongMemEval), LoCoMo (Maharana et al., 2024; CC BY-NC 4.0,
https://github.com/snap-research/locomo) and BEAM (Tavakoli et al., "Beyond a Million Tokens"; data CC BY-SA 4.0,
https://github.com/mohammadtavakoli78/BEAM). The judge labels and metrics are our own measurements. The LoCoMo-keyed
files are provided for non-commercial research verification, in line with LoCoMo's licence.

## Index and provenance

| Folder / file | What it is | Source and setup | Date |
|---|---|---|---|
| `sota_freeze_v1/summary.md` | Tables of the research harness's frozen design (`freeze-v1`): LongMemEval-S, LoCoMo, BEAM-1M, Claude Haiku 5.5 answering, judge agreement, practical scorecard | Research harness test run. DeepSeek V4.1 Flash answers and writes notes. Judges: Qwen3.8 Flash (primary), DeepSeek (cross). | 2026-12-09 |
| `sota_freeze_v1/final_report.json` | The same tables as numbers (accuracy, CIs, paired contrasts, per category) | same | 2026-12-09 |
| `sota_freeze_v1/longmemeval.labels.jsonl` | 2,500 rows: 500 questions x {OPM, OPM-max, FAST-B, OPM-R, RAG}; `label_primary`, `label_cross`, calls, tokens | same | 2026-12-09 |
| `sota_freeze_v1/longmemeval_fc100.labels.jsonl` | Full-context baseline, 100 speed-test questions | same | 2026-12-09 |
| `sota_freeze_v1/longmemeval_haiku.labels.jsonl` | 1,000 rows: 500 questions x {OPM@haiku, RAG@haiku}. Claude Haiku 5.5 answers; the notes were still written by DeepSeek | same, Haiku answering | 2026-12-09 |
| `sota_freeze_v1/locomo.labels.jsonl` | 7,700 rows: 1,540 questions (categories 1-4, all ten conversations) x {OPM, OPM-max, FAST-B, OPM-R, RAG} | same | 2026-12-09 |
| `sota_freeze_v1/locomo_rund_mem0_fc_ragk2.labels.jsonl` | 4,620 rows: the same 1,540 questions x {`RunD:mem0`, `RunD:FC`, `RunD:RAG-k2`}. `RunD:mem0` is mem0's open-source SDK run under mem0's LoCoMo protocol with the same answer model, using mem0's own answer prompt; `RunD:FC` is full context; `RunD:RAG-k2` is mem0's best RAG setting. Re-judged by the same two judges as every other row. | same | 2026-12-09 |
| `sota_freeze_v1/beam.labels.jsonl` | 2,800 rows: 700 BEAM-1M questions x {OPM, FAST-B, OPM-R, RAG}; `score_primary`, `score_cross` (rubric score 0 to 1, Kendall-tau score for event ordering), calls, tokens | same, the benchmark authors' judge prompt | 2026-12-09 |
| `sota_freeze_v1/latency_lme.metrics.jsonl`, `latency_locomo.metrics.jsonl` | The latency run: 50 LongMemEval held-out and 50 LoCoMo conv 4-10 questions, uncached, concurrency 1, systems asked in a seeded order. `latency_s`, `search_s`, calls, tokens. | same | 2026-12-09 |
| `product_scorecard/PRODUCT_SCORECARD.md`, `scorecard.json` | The product parity scorecard: one row per mode, every cell tagged with its source, paired contrasts | The shipped package run with DeepSeek V4.1 Flash on wheel code-tree `e35fd84e...` (identical to the measured alpha-2 code `c47d56ba...`, which the release matches apart from comments and docstrings, except the MCP `recall` default). Judges: Qwen3.8 Flash and DeepSeek. | 2026-12-10 |
| `product_scorecard/items.<bench>.<mode>.jsonl` | Per item: labels (primary and cross), calls, tokens, dollars (reported and list price), latency. `locomo`: conv 4-10, 300 questions sampled stratified by category (seed 0), modes `fast`, `fast-max`, `deep`, `lexical`, `rag`, `recall-only@10`, `recall-only@30` (Claude Haiku 5.5 as the host). The `fast-max`, `deep` and `lexical` rows are the last successful row per question after re-runs that retried provider rate-limit errors. `lme`: the 100 speed-test questions, modes `fast`, `rag`. | same | 2026-12-10 |
| `product_scorecard/writes.jsonl` | Per conversation (LoCoMo) or question haystack (LongMemEval) write statistics from each unit's last write record (the calls-log totals, which include repeated writes from re-runs, are in `product_scorecard/scorecard.json`): sessions, write calls, tokens, dollars, seconds, notes, SQLite bytes, history tokens | same | 2026-12-10 |
| `gemma_l4_recheck/summary.md`, `scorecard.json`, `labels.jsonl` | Gemma 4 E4B on one L4: alpha-2 `fast`, `fast-max`, `deep`, alpha-1 `fast`, RAG on the 100 speed-test questions | vLLM serving on one rented L4, Qwen3-30B-A3B judge (LongMemEval prompts) | 2026-12-10 |

Research names to product modes: OPM = `fast`, OPM-max = `fast-max`, OPM-R = `deep`, FAST-B = alpha-1 `fast`.

## Not in this folder

- `fast-max`, `deep` and the lexical fallback on LongMemEval or BEAM with the shipped package: not run. They were measured on
  LoCoMo (300 questions) only.
- The research harness's per-item row files with predictions: they contain dataset-derived text and are not redistributed.

## Reading the files

- Labels are booleans (`true` = judged correct). `label_primary` is Qwen3.8 Flash; `label_cross` is DeepSeek.
- `status` is `ok` for every row in the research files. Rows with a provider error would count as wrong; none remain in the
  package files.
- `latency_s` in `items.*` and the latency files is end to end at concurrency 1. The research label files carry no latency:
  use the latency files.
- Dollars: `usd_list` is tokens times list price per million tokens (DeepSeek $0.045 in / $0.27 out, Haiku $0.10 / $0.50);
  `usd_reported` is the provider's reported cost, with cache discounts.

Method: 95% CIs are percentile bootstraps (10,000 resamples, seed 0); paired contrasts use a paired bootstrap and exact
McNemar. See `../../docs/BENCHMARKS.md`.

Held-out split: LongMemEval "held-out 350" is the 500 questions minus the 150 development ids in
`../data/subsets/lme_dev_150_ids.txt`. For LoCoMo, "conv 4-10" (1,155 questions) excludes the development conversations
conv-26, conv-30 and conv-41. Filter the `*.labels.jsonl` files by these to recompute the held-out rows.

Which tool made which table: the paired contrasts and the subset comparisons come from `evaluation/scorecard/compare.py`
(paired bootstrap and exact McNemar). The cells of `product_scorecard/PRODUCT_SCORECARD.md` and `scorecard.json` come from
`evaluation/scorecard/summarize.py` (`table`): 95% percentile bootstrap, 10,000 resamples, seed 0, items in run-file order.
