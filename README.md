# OPM (Origin-Paged Memory)

**Long-term memory for AI apps and agents that keeps exact quotes, with receipts.**

OPM stores everything verbatim, writes short notes when text is saved, and answers from the notes ranked for each question
plus the exact stored quotes behind them. Every answer cites its quote, its source and its date. All of it lives in one
local SQLite file. It works with any OpenAI-compatible model, or with no model at all. Its MCP server plugs it into
Claude Code, Claude Desktop and Cursor.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)

> Alpha (0.1.0a2). The package is `opmem`, the MCP command is `opmem-mcp`. The API may change before 1.0.

## Why OPM

Three things set OPM apart. Each one is backed by a measurement in [docs/WHY_OPM.md](docs/WHY_OPM.md).

1. **The accuracy comes from the memory design, not the model, so it runs cheap.**
   - Search is keyword search plus a small embedding model on your CPU. It makes no language-model or paid API calls.
   - The paid model calls are one per saved session and usually one per answer (1.08 per question on average).
   - On LongMemEval-S (all 500), OPM scores 90.2 with DeepSeek V4.1 Flash answering and 90.6 with Claude Haiku 5.5.
     RAG with the same models scores 73.2 and 78.2.
2. **Memory is kept intact, indexed and traceable.**
   - Most memory layers rewrite what you said into extracted facts, summaries or graph edges when they save.
   - OPM keeps every conversation word for word, with its source and date (the *origin pages*). It adds an index on
     top: short notes and names written when a session is saved. In Claude Code, Claude writes them, so no extra key
     is needed.
   - The notes find the right part of the history. The answer is read from the original words and cites its quote,
     source and date.
   - Under mem0's own LoCoMo protocol, with the same model, OPM scores 87.7 against mem0's open-source SDK at 81.0.
3. **Unlimited history through a fixed window.**
   - However long the history grows, `fast` shows the model at most 11 stored rounds and the 30 notes ranked best for
     the question.
   - On BEAM-1M, where each history is about a million tokens, OPM answers with about 15,300 input tokens per question
     and scores 65.2, against RAG's 58.1.

```mermaid
flowchart LR
  subgraph Write["add() / remember"]
    T[conversation text] --> P[(origin pages:<br/>verbatim rounds)]
    T --> N[save-time notes + names<br/>by a model or the host]
    N --> I[(index: names, notes,<br/>embeddings, keywords)]
    P --> I
  end
  subgraph Read["ask(mode='fast')"]
    Q[question] --> R[rank notes for the question<br/>top 30]
    Q --> S[hybrid search over pages]
    R --> E[exact quotes behind<br/>notes and hits]
    S --> E
    E --> A[answer + citations<br/>quote, source, date]
  end
  I --> R
  I --> S
```

How it works in detail: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Install

```bash
pip install opmem
```

Requires Python 3.10+, on Windows, macOS or Linux. On first use it downloads a small embedding model
(`BAAI/bge-small-en-v1.5` through fastembed, CPU only). No GPU is needed.

## Quickstart

### Library, no model needed

```python
from opmem import Memory

m = Memory("memory.db")                                   # one local SQLite file
m.add("I adopted a beagle named Biscuit from the Maple Shelter.", user_id="alice")
m.flush()                                                 # wait for background indexing (optional)
for hit in m.search("what is my dog called?", user_id="alice"):
    print(hit["quote"])                                   # the exact stored text, with its source and date
m.forget(user_id="alice")                                 # hard delete: rows, index entries, embeddings, notes
```

### Library, with a model for notes and `ask()`

```python
from opmem import Memory

# Any OpenAI-compatible endpoint. The key is read from the NAMED environment variable at call time, never stored.
m = Memory("memory.db", model="deepseek/deepseek-v4.1-flash-1017",
           base_url="https://openrouter.ai/api/v1", api_key_env="OPENROUTER_API_KEY")
m.add([{"role": "user", "content": "I moved to Lisbon in March."}], user_id="alice")
m.flush()
out = m.ask("Where do I live now?", user_id="alice")      # mode="fast" by default
print(out["answer"], out["citations"])                    # citations: [{quote, source_id, session, timestamp}]
```

Local models work the same way. For Ollama, use `Memory("memory.db", model="llama3.2", base_url="http://localhost:11434/v1")`.
See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) and [examples/](examples/).

### Claude Code (MCP), no key needed

```bash
claude mcp add opmem -- opmem-mcp
```

Then ask Claude to remember things and to recall them later. The tools are:
- `remember(text, session, tags, notes, names)`: Claude writes the notes and names itself;
- `recall(query, limit, mode, notes_limit=30)`: exact quotes, then the notes ranked for the query;
- `forget`, `stats`;
- `ask`, only when a model is configured.

Memories are stored per project in `.opmem/memory.db`, or in one global store with `--global`. For Claude Desktop, Cursor
and other clients, see [docs/INSTALL.md](docs/INSTALL.md).

## Modes

| Mode | What it does | Status |
|---|---|---|
| `search` / `recall` | exact quotes from hybrid search (embeddings + keywords, expanded through shared names), plus ranked notes in `recall`; no model | stable |
| `ask(mode="fast")` | the 30 notes ranked for the question + quotes → one answer call (rarely a second) | default |
| `ask(mode="fast-max")` | fast plus the notes of the sessions it read | experimental: costlier and not more accurate than `fast` (-1.7 on LoCoMo 300, not significant) |
| `ask(mode="deep")` | reads more pages over several steps | experimental: slower and less accurate than `fast` (-8.3 on LoCoMo 300, significant) |

Without save-time notes (no model when the text was saved), `fast` falls back to its lexical variant. Details and
measured numbers: [docs/MODES.md](docs/MODES.md).

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg">
  <img alt="Benchmark scores with 95% confidence intervals: OPM, its first alpha, mem0 open-source and RAG with DeepSeek V4.1 Flash, plus mem0's published platform numbers" src="docs/assets/benchmarks-light.svg" width="860">
</picture>

The chart uses all questions, including those used during development, to match the question sets mem0 reports on.
The held-out scores are in the table below.

### At a glance

These are the open-source package's `fast` mode results, with DeepSeek V4.1 Flash answering. Scores are on held-out
questions that were never used to tune the design.

| Benchmark | First alpha → now | vs RAG, same model | Tokens / query | Latency p50 | Cost / query |
|---|---|---|---|---|---|
| LongMemEval-S, held-out 350 | 82.6 → **90.9** | +18.9 [+14.3, +23.4] | 8.5K | 1.08 s | $0.0004 |
| LoCoMo, conversations 4–10 (1,155 q) | 82.9 → **87.7** | +12.0 [+9.9, +14.3] | 3.9K | 0.97 s | $0.0002 |
| BEAM-1M (700 q, ~1M-token histories) | 62.2 → **65.2** | +7.2 [+4.7, +9.7] | 15.3K | not measured | $0.0008 |

How each column is measured:
- **Tokens:** the full prompt sent to the answering model, per question.
- **Latency:** question to final answer, including the model call. Measured uncached, one question at a time, on 50
  questions.
- **Cost:** list price.
- **Intervals:** paired bootstrap 95% CIs.
- **Judges:** two LLM judges (primary Qwen3.8 Flash, cross-check DeepSeek), each with the benchmark's official judge
  prompt.

Every number comes from [docs/BENCHMARKS.md](docs/BENCHMARKS.md), which links to the per-question judge labels in
[evaluation/results/](evaluation/results/).

### We ran mem0 too, with the same low-cost model

mem0's README reports its managed platform. We also ran **mem0's open-source SDK** (2.2.1, its current additive
pipeline) on LoCoMo, using mem0's own evaluation protocol and answer prompt. The answering model and the judges were the
same as for OPM.

| LoCoMo, conversations 4–10 (1,155 q) | Score [95% CI] | Tokens / query |
|---|---|---|
| **OPM `fast`** | **87.7** [85.8, 89.5] | 3.9K |
| mem0 open-source SDK | 81.0 [78.8, 83.3] | 1.7K |
| RAG | 75.7 [73.2, 78.1] | 1.9K |

OPM − mem0 = **+6.7 [+4.4, +8.9]** (129 vs 52 discordant questions, McNemar p = 1e-8).

Two settings to know:
- We used the mem0 protocol's retrieval setting of 10 memories per speaker, as in mem0's paper. mem0's current harness
  retrieves 200.
- mem0 states that its platform has optimizations the open-source SDK does not.

### Next to mem0's published platform numbers

mem0 publishes 92.5 on LoCoMo, 94.4 on LongMemEval and 64.1 on BEAM-1M for its managed platform. Here is what sits
behind those numbers and ours:

| | mem0 managed platform (published) | OPM open-source package |
|---|---|---|
| LoCoMo, all 1,540 questions (categories 1–4) | 92.5 | 89.4 [87.8, 90.8] |
| LongMemEval, all 500 questions (OPM: the -S variant; mem0: variant not stated) | 94.4 | 90.2 [87.6, 92.6] |
| BEAM-1M, 700 questions | 64.1 | **65.2** [62.5, 68.0] |
| Answering model | not stated; its evaluation code defaults to GPT-5 | DeepSeek V4.1 Flash |
| Judge | not stated (code default GPT-5); mem0's own CORRECT/WRONG prompt | Qwen3.8 Flash and DeepSeek, official prompts |
| Tokens / query | about 7K with top-200 memories (what is counted is not stated) | 3.9K / 8.5K / 15.3K (full answer prompt) |
| Open source | no; mem0 says the platform has optimizations not in the SDK | yes, Apache-2.0, the code you install |

With a low-cost open model, the open-source package comes within 3–4 points of mem0's managed platform on LoCoMo and
LongMemEval, and is level on BEAM-1M. The models, judge prompts and retrieval budgets differ, so this is context, not a
controlled comparison. The controlled comparison is the same-model mem0 run above.

What else to know:
- **Research run and package.** The headline runs used the research harness that the package was built from. On the
  same questions, the shipped package scores the same: LoCoMo 300 88.3 vs 88.3, LongMemEval 100 88.0 vs 89.0. See the
  [product scorecard](evaluation/results/product_scorecard/PRODUCT_SCORECARD.md).
- **Another answering model.** With Claude Haiku 5.5 answering (LongMemEval-S, all 500), OPM scores 90.6
  [88.0, 93.0] and RAG 78.2.
- **Held-out vs all.** The design was developed on questions outside the held-out sets. The "all" rows include those
  development questions.
- **Small models gain less.** With Gemma 4 E4B on one GPU (100 LongMemEval questions), `fast` scored 76 [67, 84] and RAG
  64.
- **Abstention.** On BEAM's abstention category, OPM scores 63.6 and RAG 80.0 by the primary judge. By the cross judge the
  gap is −4.3 [−10.0, 0.0]. See [Limitations](#limitations).

## Practical scorecard

Per-question costs of the shipped package on 300 LoCoMo questions (conversations 4–10), with DeepSeek V4.1 Flash unless stated. Latency is end to end, one question at a time. Full table, all modes:
[evaluation/results/product_scorecard/](evaluation/results/product_scorecard/PRODUCT_SCORECARD.md).

| | `fast` | RAG | Claude Code path (Haiku 5.5 host answers from `recall`) |
|---|---|---|---|
| Accuracy, primary judge [95% CI] | **88.3** [84.7, 92.0] | 75.0 [70.0, 79.7] | 86.0 [82.0, 89.7] |
| Model calls / question | 1.08 | 1.00 | 1.00 host call, 0 library calls |
| Input tokens / question | 3,919 | 1,934 | 4,748 (host prompt incl. recall text) |
| Cost / question (list price) | $0.00019 | $0.00010 | $0.00067 (Haiku) |
| Latency p50 / p95 (p95 interpolated) | 1.18 s / 2.61 s | 0.72 s / 1.29 s | 2.17 s / 4.14 s |
| Writes | 1 model call per session ($0.026 reported for 202 sessions) | none | 1 host call per session (the host writes the notes) |

On the same 300 questions, `fast` − RAG = +13.3 [+9.3, +17.3]. The package's `fast` and the research system score
the same: 265/300 each, +0.0 [−3.0, +3.0]. `fast` − mem0 OSS = +8.3 [+3.7, +13.0].

The Claude Code path's `notes_limit` default of 30 was set after measuring 10 vs 30 on these test questions. It matches
`fast`'s 30 ranked notes, and the [deviation is disclosed](docs/BENCHMARKS.md).

## OPM vs mem0 vs RAG

| | OPM | mem0 (open-source SDK) | Plain RAG |
|---|---|---|---|
| What is stored | everything verbatim + save-time notes | extracted memories (facts) | chunks |
| What an answer is based on | ranked notes + exact quotes, cited | retrieved memories | retrieved chunks |
| LoCoMo c4–10, same model, mem0's protocol | **87.7** | 81.0 | 75.7 |
| Storage | one local SQLite file | vector DB (+ optional graph) | vector DB |
| Model needed to store | optional (host can write notes) | yes | no |
| MCP server | built in | separate | — |

## Privacy and deletion

- Memory is one local SQLite file. Nothing leaves your machine except calls to the model endpoint you configure and the
  one-time download of the embedding model.
- No telemetry. API keys are read from the environment variable you name, at call time, and are never stored or logged.
- `forget` hard-deletes stored text, index entries, embeddings and notes. The library's `forget(user_id=...)` and the MCP tool's `forget(all=true)` clear a user's store.
  `export()` returns everything stored for a user as JSON.

## Limitations

- **Abstention:** on BEAM's abstention questions OPM scores 63.6 vs RAG's 80.0 (primary judge). A later check found
  that OPM declines about as often as RAG (56 vs 57 of 70). Its declines also name the related facts it found, which the
  primary judge often scores as wrong; the cross judge puts the gap at −4.3 [−10.0, 0.0]. On 12 of the 70, neither
  system declines. Four fixes were tried on development data; each cost 2.5–4.7 points on answerable questions, so
  none shipped.
- **Dates via MCP:** `remember` takes no timestamp; it stores the time of the call. When importing old conversations, put
  the date in the text, or use the library's `Memory.add(..., timestamp=...)`.
- **No save-time notes:** without a model at write time, `fast` falls back to a lexical design that scored 75.7 vs 88.3 on LoCoMo 300 (about RAG's level).
- **Single-user and local:** one SQLite file and no server. Concurrent writers across processes are not a target yet.
- **Benchmarks:** one run per question with LLM judges. Smaller answer models gain less than strong ones.
- **Alpha:** the API and the store schema may change; stores are migrated forward automatically.

## Roadmap

- Better abstention: catch the questions that neither OPM nor RAG declines today, without turning correct answers
  into refusals.
- A timestamp argument for MCP `remember`, and bulk import.
- A TypeScript client and a small CLI.
- More benchmark runs (repeated seeds, more models) and a hosted docs site.
- Research: moving origin paging into the model's attention itself. A first pre-registered test did not work yet; see
  [docs/WHY_OPM.md](docs/WHY_OPM.md#research-direction-origin-paging-inside-the-model). Nothing in this package depends
  on it.

## Development

```bash
make install    # pip install -e ".[dev]"
make lint test  # ruff + pytest (offline: no network, GPU or key needed)
make build      # wheel + sdist, twine check
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md) and [SECURITY.md](SECURITY.md). Reproducing the
benchmarks: [evaluation/README.md](evaluation/README.md).

## Citation

```bibtex
@article{rajgor2026opm,
  title   = {Origin-Paged Memory: Treating Language-Model Context as Virtual Memory},
  author  = {Rajgor, Aaditya},
  year    = {2026},
  journal = {Preprints},
  doi     = {10.20944/preprints202611.1367.v1}
}
```

See also [CITATION.cff](CITATION.cff). This DOI is version 1 of the preprint. The benchmark results in this README
will appear in version 2; the citation will point there once it is posted.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The benchmark datasets keep their own licences and are not
redistributed here; see [evaluation/data/README.md](evaluation/data/README.md).
