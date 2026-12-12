# FAQ

## Do I need an API key?

No, not to store, search, recall, forget or export. Those need no model. In Claude Code you do not need one either:
Claude writes the notes when it calls `remember`.

You need a model endpoint only for `ask` (answering from memory with citations), and to have a model write the save-time
notes for text stored without any. The endpoint can be a local model (Ollama, vLLM) with no key, or a hosted one such as
OpenRouter with a key. opmem reads the key from the environment variable you name, at call time. It does not store,
log or write it. See [CONFIGURATION.md](CONFIGURATION.md).

## What about privacy?

- No telemetry, analytics or update checks.
- The network is used for two things only: the one-time download of the embedding model, and the model endpoint you
  configure, if any. opmem never falls back to a default or environment-provided endpoint.
- Without a model, your text never leaves your machine. With one, the text of what you store and ask is sent to that
  endpoint. Pick it accordingly, or use a local model.
- The MCP server does not log memory text or keys.

## Where does my data live?

In one SQLite file on your machine. For the library it is the `path` you pass (default `~/.opmem/default.db`). For the
MCP server it is `<project>/.opmem/memory.db`, or `~/.opmem/global.db` with `--global`, or the file you name with
`OPMEM_PATH`. The embedding model cache is a separate folder. [INSTALL.md](INSTALL.md) has the exact rule.

## How do I delete everything?

Ask the assistant to call `forget` with `all=true`, or call `mem.forget(user_id="...")` in the library. That is a hard
delete: rows, notes, names, embeddings and index entries go, and the file is vacuumed. To remove it from disk
altogether, delete the database file (or the `.opmem/` folder) and the embedding cache folder, then
`pip uninstall opmem`.

## Why store exact quotes instead of summaries?

A summary can lose or change the detail a later question needs (a date, a number, a name), and you cannot tell afterwards
what was lost. Exact quotes keep the evidence. Notes are written on top as an index to help find and connect the quotes,
and they are shown to the answering model with a reminder to check them against the quotes. Citations returned by `ask`
are the stored text, character for character, so you can verify an answer.

## How much does it cost per question?

With no model, nothing. With a hosted model, there are two kinds of calls.

- Saving: one call per session, in the background. In the product test run with DeepSeek V4.1 Flash, 202 LoCoMo sessions
  cost $0.026 as reported by the provider ($0.029 at list price). If the host (Claude Code) writes the notes, opmem makes no model call at all.
- Asking: `fast` makes about 1.1 calls per question. In the research runs with DeepSeek V4.1 Flash the list-price cost
  was about $0.0004 per LongMemEval question and $0.0002 per LoCoMo question, against about $0.00025 and $0.0001 for a plain
  retrieval-and-answer baseline. These come from the benchmark runs; your cost depends on your model, its price and the
  size of your history. See [BENCHMARKS.md](BENCHMARKS.md).

## Does it need a GPU?

No. Embedding runs on CPU (bge-small, about 65 MB). If you run a model locally, a GPU helps that model, not opmem. The
small-model measurements in [MODES.md](MODES.md) used Gemma 4 E4B on one L4 GPU.

## Which model should I use?

Any OpenAI-compatible endpoint works. The published numbers used DeepSeek V4.1 Flash through OpenRouter, so that is the
tested choice. A small local model also works, with lower accuracy: on the same 100 questions, `fast` scored 76% with
Gemma 4 E4B and 88 to 89% with DeepSeek (the shipped package scored 88 and the research run 89, on the same 100
questions; [MODES.md](MODES.md), [BENCHMARKS.md](BENCHMARKS.md)). Notes are written once per session, so the note-writing model
matters as much as the answering model.

## How does it compare with mem0?

On LoCoMo (conversations 4 to 10, 1,155 questions), with the same answering model and mem0's own LoCoMo protocol, OPM
scored 87.7 and mem0's open-source SDK scored 81.0 (difference +6.7 points, 95% CI +4.4 to +8.9). That compares OPM with
mem0's open-source SDK, not its managed platform. It is one run each, graded by an LLM judge. Other vendors' published
numbers are self-reported and are not comparable with ours. The full table and caveats are in
[BENCHMARKS.md](BENCHMARKS.md).

## Can I use it with an existing chat history?

Yes. Add each conversation with `Memory.add(messages, session_id=..., timestamp=...)`. Give each day its own session id:
a session keeps the date of its first `add`.

## What are the limitations?

- **Abstention.** On BEAM-1M, OPM improved overall (65.2 against 58.1 for a plain retrieval baseline) but got worse at
  abstention, the questions where the right answer is that the history does not say (63.6 against 80.0 by the primary judge; −4.3 points by the cross judge). OPM declines about as often as RAG, but its
  declines name the related facts it found, which one judge often scores as wrong. If your
  application depends on a memory that says "I don't know" reliably, test it.
- **No timestamp in the MCP `remember` tool.** It stores the time of the call. If you import old conversations through
  MCP, write their date in the text. The library's `Memory.add(timestamp=...)` accepts one.
- **One session, one date.** A session keeps the date of its first `add`; later rounds inherit it.
- **Single user, local file.** opmem is a library and a local MCP server over one SQLite file. There is no multi-user
  server, sync, or access control. Use one store per person.
- **Partial deletes with host-written notes.** Deleting one round of a session whose notes the host wrote keeps the
  notes, because opmem cannot rewrite them and they may still quote the round. Forget the whole session to remove them.
- **Benchmarks are single runs graded by LLM judges.** Gaps of a few points are within noise.
- **Early version.** The API may change before 1.0. The file format has a version number and is upgraded in place, so
  copy your file first.

## Why is the first call slow?

The first embedding downloads the model (about 65 MB) and loads it. After that it is cached on disk. In the MCP server,
the first `remember` pays this cost.

## Can I use it offline or behind a firewall?

Yes, once the embedding model is on disk. On first use opmem downloads BAAI/bge-small-en-v1.5 (about 65 MB) from
Hugging Face. A network that blocks Hugging Face gives this error: `Could not load model BAAI/bge-small-en-v1.5 from any
source`. There are three ways around it:

- **Pre-download on a machine with access**, then copy the cache folder across. This command fetches the model:
  `python -c "from opmem.embed import FastEmbedder; FastEmbedder().embed_query('warm up')"`. The cache is
  `%LOCALAPPDATA%\opmem\fastembed` on Windows and `~/.cache/opmem/fastembed` elsewhere.
- **Point opmem at a folder you control.** Set `FASTEMBED_CACHE_PATH` to a directory that already holds the model, for
  example a shared drive.
- **Use an internal Hugging Face mirror.** Set `HF_ENDPOINT` to its URL, if your company runs one.

Once the model is cached, storing and searching need no network. Only the model endpoint you configure for notes and
`ask` is ever contacted.

## Can I run it in a server or for many users?

The `user_id` argument keeps several users' memories apart inside one file, and the library is safe to share between
threads. It is still one local SQLite file with no authentication, so it is not designed as a multi-tenant service.

## How do I report a bug or contribute?

See `CONTRIBUTING.md` in the repository root.
