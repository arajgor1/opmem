# Evaluation

This folder holds what is needed to measure the package and to check our numbers: the scorecard drivers, the judge runner,
id lists and the results. It does not hold any benchmark text (see "Data policy").

```
evaluation/
  scorecard/   drivers that run the shipped `opmem` package on LongMemEval and LoCoMo, summary and compare tools
  judges/      judge prompts (verbatim, with source and licence), the key-free judge runner, judge settings
  data/        download instructions and item-id subsets (no benchmark text)
  results/     per-item ids, judge labels and numeric metrics, and the reports built from them
```

## What the scorecard measures

For each product mode, on the same questions and the same answering model:

- accuracy, scored by two LLM judges (a primary and a cross-check, `judges/README.md`), with a 95% bootstrap interval and,
  for paired comparisons, an exact McNemar test;
- model calls per question, input and output tokens per question, dollars per question;
- latency per question, p50 and p95 (concurrency 1 only);
- write cost: model calls and dollars per saved session, and dollars per 1,000 history tokens;
- storage: SQLite bytes per 1,000 history tokens (and per LoCoMo conversation).

A cell is only ever computed from rows of its own mode. A mode with no rows for a column shows "not measured"; error rows
and unjudged rows count as wrong, and the cell prints how many there were. Every number in this repository's reports traces
to a file under `results/`.

## Where the numbers come from

Two kinds of runs exist and they are kept apart.

1. **Research runs** (the headline benchmark tables) come from the research harness that the package was developed in, with
   frozen designs (OPM, OPM-max, OPM-R, RAG, and mem0's open-source SDK under mem0's own LoCoMo protocol with the same
   answering model). That harness is not part of this repository; its per-item judge labels and metrics are in `results/`.
2. **Product parity runs** drive the code in this repository (`opmem`) through the drivers below, on subsets of the same
   questions, with the same answering model and the same judges. They exist to show that the shipped package reproduces
   the research numbers within sampling noise, and they add the practical columns (calls, tokens, dollars, latency, write
   cost, storage) for the shipped modes. See `results/` for both and `docs/BENCHMARKS.md` for the discussion and caveats.

Mapping of research names to product modes: OPM = `ask(mode="fast")`, OPM-max = `fast-max` (experimental), OPM-R = `deep`
(experimental), RAG = the retrieval baseline. Each benchmark was run once; the intervals describe question sampling, not
run-to-run variation.

## Setup

```
pip install -e .            # opmem and its dependencies, from the repository root
pip install numpy           # summary and compare tools (scipy only for BEAM event ordering)
```

Download the data (`data/README.md`), then set the endpoint and models. The key lives only in an environment variable;
pass its NAME with `--api-key-env` (never the key itself, never in a file):

```
OPMEM_BASE_URL=https://openrouter.ai/api/v1
OPMEM_MODEL=deepseek/deepseek-v4.1-flash-1017          # the answering and note-writing model of our results
OPMEM_HOST_MODEL=anthropic/claude-haiku-5.5            # the host model of the Claude Code path
```

Any OpenAI-compatible endpoint works (a local vLLM or llama.cpp server needs no key: omit `--api-key-env`). The settings
files `scorecard/settings_openrouter.json` (provider pin `cohere/fp8` with no fallback, reasoning off, usage reporting) and
`scorecard/settings_openrouter_host.json` (usage reporting only) are OpenRouter specific; drop `--request-extra` elsewhere.
`scorecard/prices_openrouter.json` gives the list prices used when an endpoint reports no cost.

## Spend cap and the calls log

Every driver needs `--out rows.jsonl --calls-log calls.jsonl --max-usd N --prices <prices json>`. Before each call the
wrapper reserves a worst case (message characters / 3 as input tokens at the input price, plus `max_tokens` at the output
price) and refuses the call if spent + outstanding reservations + this reservation would pass `--max-usd`. A call's cost is
the endpoint's reported cost when it gives one, else list price times tokens, and a call that raises is charged its
reservation. The calls log is append-only and holds role, times, tokens and cost of every call, never message text; on a
rerun the spend restarts from the larger of the rows file and the calls log, so the cap holds across resumes and kills.
Finished items are skipped on a rerun; items that errored are retried. The cap is per calls log.

## Reproduction commands

Run from the repository root. `COMMON` below stands for
`--out X.rows.jsonl --calls-log X.calls.jsonl --max-usd N --prices evaluation/scorecard/prices_openrouter.json --api-key-env LLM_API_KEY --request-extra evaluation/scorecard/settings_openrouter.json`
with a different `X` and cap per row. Ids files select the subsets of `data/README.md`; `--data` is the downloaded file.

| Row | Command |
|---|---|
| `fast`, LongMemEval speed-test 100 | `python -m evaluation.scorecard.drive_package --bench lme --data longmemeval_s_cleaned.json --ids-file evaluation/data/subsets/lme_speed_test_100_ids.txt --mode fast COMMON` |
| `fast`, LoCoMo | `python -m evaluation.scorecard.drive_package --bench locomo --data locomo10.json --convs conv-42,conv-43,conv-44,conv-47,conv-48,conv-49,conv-50 --mode fast COMMON` (all 1,155 questions; add `--ids-file evaluation/data/subsets/locomo_c4_10_300_ids.json` for the 300-question subset) |
| `fast-max` (experimental) | the `fast` command with `--mode fast-max` |
| `deep` (experimental) | the `fast` command with `--mode deep` |
| lexical fallback (no write model) | the `fast` command with `--no-write-model` (sessions are stored without model notes; an answer from another design than the lexical one becomes a `mode_fallback` error row) |
| RAG baseline | `python -m evaluation.scorecard.drive_rag` with the same data, ids and `COMMON` flags |
| Claude Code host path | `python -m evaluation.scorecard.drive_host --bench locomo --data locomo10.json --convs ... --notes-limit 30 --host-api-key-env LLM_API_KEY --host-request-extra evaluation/scorecard/settings_openrouter_host.json --max-usd N --out ... --calls-log ... --prices ...` |

Notes on the rows:

- `drive_package` writes each session with the package's own write path (`Memory.add` per session, then `flush`), records
  per-session calls, tokens, dollars and seconds, retries failed sessions up to the package's attempt cap, and asks every
  question with `Memory.ask`. LongMemEval writes one history per question; LoCoMo writes each conversation once and asks all
  of its questions (the write statistics sit on the conversation's first row).
- Latency rows must run at `--concurrency 1` (the default); latency cells use only concurrency-1 rows.
- `drive_host` is the Claude Code path: a host model drives the MCP tools of an in-process `opmem.mcp_server` over a `Memory`
  with no model. Per session the host writes the notes and names and the driver calls `remember`; per question the driver
  calls `recall(query, notes_limit=N)` and the host answers from the recall text only. Library model calls are counted and
  must be zero (any call stops the run). `--notes-limit` defaults to 30, the MCP default; our first host row used 10, and
  `results/` reports both. The default 30 was chosen after seeing results on these questions, so the 30 row is not an
  untouched test. `remember` takes no timestamp, so each stored round is prefixed with a `[Conversation date: ...]` line, as
  a real host would put it in the text.
- Cost scales with the history: LongMemEval histories are about 50 sessions per question, so a 100-question `fast` run makes
  thousands of write calls. Estimate from the first rows, then set `--max-usd` with headroom.

## Rate limits

Set `SC_RATE_RETRIES=N` (an integer, default 0 = no retries) to retry a call that fails with a `RateLimitError` up to N
times, waiting 2, 4, 8, 16, then 30 s between attempts. Other errors are never retried. Every attempt is reserved against
`--max-usd`, written to the calls log (retried attempts carry `"retry": k`) and charged like any failed call (its
reservation), so the cap holds across retries and a cap reached mid-retry stops the run cleanly. An invalid value stops the
run at startup. Latencies measured with retries include the backoff waits and are approximate. Our fast-max, deep and
lexical LoCoMo rows were produced with an earlier local version of the same rule (`RateLimitError` only, up to 6 retries, waits of 5, 10, 20, 40, 60 and 60 s, every attempt reserved, logged and charged, but without a `retry` tag in the calls log); the released option uses the shorter waits above.

## Judging and comparing

```
python -m evaluation.scorecard.summarize export-judge --rows X.rows.jsonl --out X.judge_in.jsonl
python -m evaluation.judges.judge X.judge_in.jsonl --judge primary ...      # see judges/README.md
python -m evaluation.judges.judge X.judge_in.jsonl --judge cross ...
python -m evaluation.scorecard.compare X.labels.primary.jsonl Y.labels.primary.jsonl
python -m evaluation.scorecard.summarize table --manifest manifest.json --release myrun --out-md scorecard.md --out-json scorecard.json
```

`compare` prints the paired difference in points with a 95% bootstrap interval (10,000 resamples, seed 0) and the exact
McNemar test on the common ids. `summarize table` builds the scorecard table from a manifest (JSON, or YAML if `pyyaml` is
installed) of `{rows, judged, mode, bench, source}` entries, with every cell tagged by source, benchmark and model.

## Data policy

We ship no dataset text. That covers questions, gold answers, conversations and model predictions for LongMemEval (MIT),
LoCoMo (CC BY-NC 4.0, non-commercial) and BEAM (CC BY-SA 4.0). `results/` holds only item ids, the system or mode, judge
labels and numeric metrics. The drivers' working files (`*.rows.jsonl`, `*.calls.jsonl`, `*.judge_in.jsonl`) and the judge outputs (`*.labels.primary.jsonl`, `*.labels.cross.jsonl`, whose `reply` field can repeat answer text) do contain the text and stay local (they are gitignored). Datasets are downloaded by
you from their own sources (`data/README.md`).

## Tests

`python -m pytest -q tests/evaluation` runs the drivers, the judge runner and the compare tool offline with fake models: no
network, no GPU, no key.
