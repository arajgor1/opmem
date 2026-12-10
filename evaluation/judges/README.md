# Judges

Accuracy in this repository is scored by an LLM judge that reads the question, the gold answer and the system's answer.
The runner is key-free: `python -m evaluation.judges.judge` talks to any OpenAI-compatible endpoint, and the key is read
only from an environment variable whose NAME you pass with `--api-key-env`.

## Which prompt for which benchmark

| Benchmark | Prompt file | Source (verbatim) | Licence of the source | Label |
|---|---|---|---|---|
| LongMemEval | `prompts_longmemeval.py` | LongMemEval `src/evaluation/evaluate_qa.py` (five templates: generic, temporal, knowledge-update, preference, abstention) | MIT | `"yes"` in the reply, `max_tokens` 10 |
| LoCoMo | `prompts_locomo.py` | mem0 `evaluation/metrics/llm_judge.py`, `ACCURACY_PROMPT`, commit `aae5989e78` | Apache-2.0 | JSON `{"label": "CORRECT" or "WRONG"}`, `response_format` json_object, `max_tokens` 200 |
| BEAM | `prompts_beam.py` | BEAM `src/prompts.py` `unified_llm_judge_base_prompt` and the `llm_equivalence` system message of `src/evaluation/compute_metrics.py`, commit `b2da22e` | MIT (code) | score 0 / 0.5 / 1 per rubric item, averaged; event ordering uses the official LLM-aligned Kendall tau (needs `scipy`) |

Each prompt file starts with a header giving the source repository, file, commit and licence (the LongMemEval commit is
not pinned in our records). The prompt text is not edited; only the judge model differs from the originals (LongMemEval's
script used gpt-4o, mem0's gpt-4o-mini, BEAM's gpt-4.1-mini). LoCoMo category 5 (adversarial) is excluded, as in mem0's
evaluation. An unparseable LoCoMo reply counts as wrong and is flagged `parse_error` in the label record.

## Judge models used for the results in this repository

| Judge | Role | Model | Endpoint pin | Settings |
|---|---|---|---|---|
| `primary` | primary judge (a different family from the answering model, to limit self-preference) | `qwen/qwen3.8-flash` | provider `alibaba`, no fallback (`settings_primary.json`) | temperature 0, reasoning off |
| `cross` | cross-check judge | `deepseek/deepseek-v4.1-flash-1017` | provider `cohere/fp8`, no fallback (`settings_cross.json`) | temperature 0, reasoning off |

Both were called through OpenRouter's OpenAI-compatible API (`https://openrouter.ai/api/v1`); the settings files hold
only the provider pin, the reasoning switch and `usage: include` (cost reporting). Reported accuracy is with the primary
judge; the cross judge is a check, and both judges' labels are kept in `evaluation/results/`. The judges are LLMs, not
humans: they disagree on some items, and one judge can be more lenient than another, so compare systems only under the
same judge.

## Use

```
# 1. rows -> judge input (id, bench, qtype, abstention, question, answer, prediction, status)
python -m evaluation.scorecard.summarize export-judge --rows run.rows.jsonl --out run.judge_in.jsonl

# 2. judge it, once per judge (reruns resume and skip finished ids). The key sits in the environment variable you name
#    with --api-key-env (here JUDGE_API_KEY); it is never an argument.
python -m evaluation.judges.judge run.judge_in.jsonl --judge primary \
    --base-url https://openrouter.ai/api/v1 --model qwen/qwen3.8-flash \
    --api-key-env JUDGE_API_KEY --request-extra evaluation/judges/settings_primary.json --max-usd 1.0
python -m evaluation.judges.judge run.judge_in.jsonl --judge cross \
    --base-url https://openrouter.ai/api/v1 --model deepseek/deepseek-v4.1-flash-1017 \
    --api-key-env JUDGE_API_KEY --request-extra evaluation/judges/settings_cross.json --max-usd 1.0
# -> run.labels.primary.jsonl, run.labels.cross.jsonl   ({"id", "label", ...})

# 3. compare two systems on their common ids
python -m evaluation.scorecard.compare a.labels.primary.jsonl b.labels.primary.jsonl
```

`--max-usd` stops the run when the endpoint-reported cost reaches the cap (checked before each call, so the last call can
pass it slightly); a local server reports no cost, so the cap then counts 0.

## Attribution

The judge prompts are the work of their authors and are reproduced unchanged under their licences: LongMemEval (Wu et al.,
MIT), mem0 (mem0ai, Apache-2.0) and BEAM (Tavakoli et al., MIT code). Their repositories remain the reference for the exact
files. The LoCoMo and BEAM datasets themselves are not redistributed here; see `evaluation/data/README.md`.
