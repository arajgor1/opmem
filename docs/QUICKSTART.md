# Quickstart

OPM (Origin-Paged Memory) gives an AI tool or your own program a long-term memory in one SQLite file on your machine.
It stores what you give it word for word, and it gives back exact quotes with their dates. The Python package is
`opmem`; the MCP server command is `opmem-mcp`.

This page gets you from nothing to a working memory in a few minutes:

1. [Install](#1-install)
2. [Use it as a library with no model](#2-use-it-as-a-library-no-model-needed)
3. [Ask questions with a model](#3-ask-questions-with-a-model)
4. [Use it in Claude Code](#4-use-it-in-claude-code)

## 1. Install

You need Python 3.10 or newer.

`pip install opmem` will work once the package is published. It is not on PyPI yet, so install from source or from a
wheel.

From a clone of this repository:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install .
opmem-mcp --help
```

From a wheel file (build one with `pip install build && python -m build`, or use one you were given):

```bash
pip install dist/opmem-0.1.0a2-py3-none-any.whl
```

The first time something is stored or searched, the embedding model (BAAI/bge-small-en-v1.5, about 65 MB) is
downloaded once and cached. That needs internet once. After that, storing and searching run locally.

## 2. Use it as a library, no model needed

Storing, searching, forgetting and exporting need no language model and no API key. Every call takes a `user_id` (any
non-empty string; the default is `"default"`).

```python
from opmem import Memory

with Memory(path="demo.db") as mem:
    mem.add([{"role": "user", "content": "I adopted a dog named Biscuit in March."},
             {"role": "assistant", "content": "Congratulations! Biscuit is a great name."}],
            user_id="me", session_id="chat-1")
    mem.add([{"role": "user", "content": "My sister Lena moved to Lisbon last week."}],
            user_id="me", session_id="chat-2")
    mem.flush()                                   # wait for background indexing (optional)

    for hit in mem.search("what is my dog called?", user_id="me", limit=3):
        print(round(hit["score"], 2), hit["quote"])

    print(mem.forget("me", session_id="chat-1"), "rounds deleted")
    export = mem.export("me")
    print([s["session_id"] for s in export["sessions"]])
```

What to know:

- `add` takes a string (one memory) or a list of `{"role", "content"}` messages. A user message and the assistant reply
  right after it are stored as one round. It returns the new round ids at once. Indexing runs in the background and
  `search` never waits for it.
- `search` returns `[{quote, source_id, session_id, session, timestamp, score}]`, best first. `mode="keyword"` is
  exact-word search (SQLite FTS5 BM25).
- `forget(user_id, session_id=...)` deletes one session, `memory_id=...` deletes one round, and with neither it deletes
  everything of that user. Deletion is permanent.
- `export(user_id)` returns everything stored for the user as plain data.
- `add(..., timestamp=...)` takes a datetime or an ISO string. Without it, the time of the call is used.

You can also write the notes and names yourself. `add(..., notes=[...], names=[...])` stores your own write-time record
of the text: up to 8 one-line notes (300 characters each) and up to 25 specific names (people, places, products, dates,
numbers). The notes are searchable at once and no model is called for that session. `recall(query)` returns the quotes
and the ranked notes together.

```python
from opmem import Memory

with Memory(path="demo-notes.db") as mem:
    mem.add("Yesterday I booked a flight to Osaka for 3 May.", session_id="trip",
            notes=["Booked a flight to Osaka for 3 May (booked the day before this session)."],
            names=["Osaka", "3 May"])
    found = mem.recall("when do I fly to Osaka?")
    print(found["results"][0]["quote"])
    print([n["text"] for n in found["notes"]])
```

## 3. Ask questions with a model

`ask` answers a question from your memories and returns the exact stored quotes it used. It needs a model on an
OpenAI-compatible endpoint. The model also writes the save-time notes (one call per session) in the background.

With a hosted model through OpenRouter. The key is read from the environment variable you name, at call time. It is
never stored or logged. Set it first, for example `export OPENROUTER_API_KEY=...` in your shell.

```python
# needs a model: run it only with OPENROUTER_API_KEY set in your environment
from opmem import Memory

with Memory(path="demo.db", model="deepseek/deepseek-v4.1-flash-1017",
            base_url="https://openrouter.ai/api/v1", api_key_env="OPENROUTER_API_KEY") as mem:
    mem.add("I adopted a dog named Biscuit in March.", user_id="me")
    mem.flush()                                   # lets the model write notes first; not required
    out = mem.ask("What is my dog called?", user_id="me")
    print(out["answer"])
    for c in out["citations"]:
        print("-", c["timestamp"], c["quote"])
```

With a local model through Ollama (no key; `ask` sends long prompts, so give Ollama a larger context window):

```bash
ollama pull llama3.2
OLLAMA_CONTEXT_LENGTH=16384 ollama serve          # PowerShell: $env:OLLAMA_CONTEXT_LENGTH = "16384"
```

```python
# needs a model: run it only with Ollama running
from opmem import Memory

with Memory(path="demo-local.db", model="llama3.2", base_url="http://localhost:11434/v1") as mem:
    mem.add("I adopted a dog named Biscuit in March.", user_id="me")
    print(mem.ask("What is my dog called?", user_id="me")["answer"])
```

`ask` returns `{answer, citations, mode, design, config}`. Each citation is `{quote, source_id, session, timestamp}`,
taken verbatim from storage. Without a model, `ask` raises `ModelRequiredError` and `search` still works.

With a model configured, opmem sends your stored text to that endpoint. Choose the endpoint accordingly. More in
[CONFIGURATION.md](CONFIGURATION.md) and [MODES.md](MODES.md).

## 4. Use it in Claude Code

```bash
claude mcp add opmem -- opmem-mcp
```

Then ask Claude to remember things and recall them later. The tools are `remember`, `recall`, `forget`, `stats`, and
`ask` if you configure a model. When Claude saves a memory it also writes the notes and names (the tool description
tells it to), so no model key is needed for notes. `recall` returns exact quotes and then the notes ranked best for
your query (`notes_limit`, default 30).

Memories are stored per project in `.opmem/memory.db`. Add `.opmem/` to `.gitignore`. For one store shared by all
projects, other tools (Claude Desktop, Cursor), and a model for `ask`, see [INSTALL.md](INSTALL.md).

## Where your data lives, and how to delete it

- Library: the file you pass as `path` (default `~/.opmem/default.db`).
- MCP server: `.opmem/memory.db` in the folder where the host starts the server, or `~/.opmem/global.db` with
  `--global`. See [INSTALL.md](INSTALL.md) for the exact rule.
- The embedding model cache: `%LOCALAPPDATA%\opmem\fastembed` on Windows, `~/.cache/opmem/fastembed` on macOS and
  Linux, or the folder in `FASTEMBED_CACHE_PATH`.

To delete part of it, use `forget`. To delete everything, close your programs, delete the database files (and the
`.opmem/` folder), remove the cache folder, then `pip uninstall opmem`.

## Next steps

- [WHY_OPM.md](WHY_OPM.md): what sets OPM apart, with the measurements behind each claim.
- [HOW_IT_WORKS.md](HOW_IT_WORKS.md): what is stored and how a question is answered.
- [MODES.md](MODES.md): `fast`, `fast-max` and `deep`, with measured numbers.
- [CONFIGURATION.md](CONFIGURATION.md): every argument and environment variable.
- [FAQ.md](FAQ.md): keys, privacy, cost, limitations.
- [examples/](../examples/): runnable scripts.
