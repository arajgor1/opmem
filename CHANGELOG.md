# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Docs
- `docs/WHY_OPM.md`: what sets OPM apart (design over model, intact and traceable memory, a fixed window over
  unlimited history), with the measurement behind each claim, the weak spots, and the research status of native
  origin attention. The README's "Why OPM" section summarises it.
- Abstention: the results of the follow-up check (OPM declines about as often as RAG; most of the BEAM gap is how the
  primary judge scores declines that name related facts) and of four fixes tried on development data, none adopted.
  README, BENCHMARKS, FAQ and WHY_OPM say so.

## [0.1.0a2] - 2026-12-10

Code identity. The code-tree hash is sha256 over the 18 `opmem/*.py` files with LF line endings, sorted by their path
relative to the repo root (for example `opmem/core/text.py`), feeding path, NUL, bytes, NUL for each file.
- This release: `8aff9bf94ab8844c57aa408ffde0480f97cee0098131057c4ef9f845eca20a39`.
- The benchmarked alpha-2 code hashes to `415aef7e…` by the same recipe (`c47d56ba…` on its original CRLF files). The
  release differs from it only in comments and docstrings, which were reworded to remove internal references: with
  docstrings stripped, the syntax trees of all 18 files are identical, and so are all string constants (prompts and
  messages).
- The package's benchmark parity runs (`evaluation/results/product_scorecard/`) used code-tree `e35fd84e…` (CRLF). That
  code differs from the benchmarked alpha-2 code only in the MCP `recall` default `notes_limit` (10 there, 30 here; see
  Changed).

Any later change to `opmem/` logic that can affect results needs a re-run and an entry here.

### Added
- `ask(mode="fast-max")` (experimental): fast with the notes of the sessions it read plus 20 ranked notes. It costs more
  per question.
- `Memory.add(..., notes=[...], names=[...])` and MCP `remember(text, session, tags, notes, names)`: the host (for
  example Claude Code) can write the notes and names, so no model is needed to write them.
- `Memory.recall()` returns quotes and notes. MCP `recall(query, limit, mode, notes_limit)` shows the most relevant notes
  after the quotes; the MCP default `notes_limit` is 30 (the library default is 10).
- `Memory(request_extra={...})` (advanced): extra request settings for the model endpoint, such as provider pins for
  OpenAI-compatible routers. Keys that look like credentials are refused.
- `ChatResult.cost`: model calls carry the cost reported by the endpoint, when it reports one.
- Schema version 2 with automatic migration of alpha-1 stores.

### Changed
- MCP `recall`: default `notes_limit` 10 → 30, the same 30 ranked notes `fast` uses. On a Claude-Code-style test
  (Claude Haiku 5.5 as host, LoCoMo 300) accuracy rose from 81.0 to 86.0. The value was chosen after seeing those test
  questions; see docs/BENCHMARKS.md.
- `ask(mode="fast")`: an empty answer is retried or replaced by a plain "the history does not mention it".
- New answer prompt (v2). The prompt shows the 30 notes ranked best for the question from any session; alpha 1 showed all
  notes of the sessions it read.

### Notes
- A store upgraded to version 2 cannot be opened by alpha 1. Copy the file first if you want to go back.
- Limitation: deleting one round of a session whose notes were written by the host keeps the session's notes. Forget
  the whole session to remove them.

## [0.1.0a1] - 2026-12-08

First private alpha.

- `Memory` library: `add`, `search`, `ask`, `forget`, `export`.
- Modes: `fast` and `deep`.
- MCP server (`opmem-mcp`) with `remember`, `recall`, `forget`, `stats` and `ask`.
- Local SQLite store. No telemetry.
