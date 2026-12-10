# Data

No benchmark text is shipped in this repository: no questions, gold answers, conversations or model predictions, for any
benchmark. Download the data yourself; the files under `subsets/` hold only item ids.

| Benchmark | Download | Licence | Used here |
|---|---|---|---|
| LongMemEval-S (cleaned) | `wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json` | MIT | 500 questions; the speed-test subset below |
| LoCoMo | `locomo10.json` from https://github.com/snap-research/locomo (`data/locomo10.json`) | CC BY-NC 4.0 (non-commercial; this is why we do not ship it) | conversations 4 to 10, categories 1 to 4 |
| BEAM | https://huggingface.co/datasets/Mohammadta/BEAM | CC BY-SA 4.0 (code: MIT) | the 1M-token split |

Put the files anywhere and pass their paths to the drivers with `--data`; nothing is read from a default location.

## Subsets (`subsets/`)

| File | Contents | How the drivers use it |
|---|---|---|
| `lme_speed_test_100_ids.txt` | 100 LongMemEval-S question ids, one per line (the "speed-test 100") | `--bench lme --ids-file evaluation/data/subsets/lme_speed_test_100_ids.txt` |
| `locomo_c4_10_300_ids.json` | 300 LoCoMo question ids (`{sample_id}-q{index}`, index = position in the conversation's `qa` list) drawn stratified by category from the 1,155 questions of conversations 4 to 10 (seed 0) | `--bench locomo --ids-file evaluation/data/subsets/locomo_c4_10_300_ids.json` |

Item ids are the benchmarks' own: LongMemEval's `question_id`, and LoCoMo's `sample_id` plus `-q` plus the question's
index in `qa` (category 5, the adversarial questions, is skipped by the loader, so ids have gaps). The LoCoMo conversations
used are `conv-42,conv-43,conv-44,conv-47,conv-48,conv-49,conv-50` (conversations 4 to 10 in the file's order); check them
against your copy of `locomo10.json` before a run.

## Development and held-out splits

- LongMemEval-S: the design was tuned on 150 development questions, listed in `subsets/lme_dev_150_ids.txt` (one id per
  line). The held-out 350 are the other questions: all 500 minus these ids.
- LoCoMo: the development conversations are `conv-26`, `conv-30` and `conv-41` (conversations 1 to 3 in the file's
  order); the held-out part is conversations 4 to 10 listed above.
- BEAM: test only, no development split.

## What may be published from a run

The drivers' `*.rows.jsonl` files contain the benchmark's questions, gold answers and the model's predictions, so they
are working files: keep them out of version control and do not redistribute them. What this repository publishes from a
run (`evaluation/results/`) is ids, system or mode, judge labels and numeric metrics (calls, tokens, dollars, latency,
storage) only.
