# Configuration

This page lists every argument of `Memory(...)`, every setting of the MCP server, and how to point opmem at a model.

## `Memory(...)` arguments

```python
Memory(path="~/.opmem/default.db", model=None, base_url=None, api_key_env=None,
       embedder=None, fast_config=None, request_extra=None)
```

| Argument | Default | Meaning |
|---|---|---|
| `path` | `~/.opmem/default.db` | The SQLite file. `~` is expanded. The file and its folder are created if missing. |
| `model` | `None` | A model name for an OpenAI-compatible endpoint, or any object with `chat(messages, max_tokens, *, role)` (for tests and embedding applications). `None` means no model: `add`, `search`, `recall`, `forget`, `export` and `stats` work, `ask` raises `ModelRequiredError`. |
| `base_url` | `None` | The endpoint URL. Required when `model` is a name (`ValueError` otherwise). opmem never falls back to a default or environment-provided endpoint. |
| `api_key_env` | `None` | The NAME of the environment variable that holds the key. Read at call time; never stored, logged or written. Without it, the placeholder key `EMPTY` is sent (a local server needs none). |
| `embedder` | `None` | An object with `embed_docs(texts)` and `embed_query(text)` returning L2-normalised float32 vectors. `None` means BAAI/bge-small-en-v1.5 through fastembed on CPU. |
| `fast_config` | `None` | A `opmem.fast.FastConfig` that replaces the defaults for `fast` and `fast-max`. Leave it alone unless you are running experiments. |
| `request_extra` | `None` | Advanced. A dict sent as the request's `extra_body` (a provider routing or reasoning setting). Applies only when `model` is a name. Credentials and headers are refused with `ValueError`, and so are the fields opmem sets itself (model, messages, max_tokens, temperature, stream, n). |

Methods and their defaults (`user_id` defaults to `"default"`):

| Method | Notes |
|---|---|
| `add(messages_or_text, user_id, session_id=None, timestamp=None, metadata=None, notes=None, names=None)` | Returns round ids at once. `timestamp` is a datetime or ISO string (UTC if naive), default now. `notes` up to 8 and `names` up to 25, each cut to 300 characters. |
| `search(query, user_id, limit=10, mode="fast")` | `mode` is `"fast"` or `"keyword"`. No model call. |
| `recall(query, user_id, limit=10, notes_limit=10, mode="fast")` | Quotes and ranked notes in one call. The MCP `recall` tool passes `notes_limit=30` by default. |
| `search_notes(query, user_id, limit=10)` | The notes ranked best for the query. Empty when no note exists. |
| `ask(question, user_id, mode="fast", question_date=None)` | `mode` is `"fast"`, `"fast-max"` or `"deep"`. `question_date` is the date the model is told the question is asked on; default now (UTC). |
| `forget(user_id=None, session_id=None, memory_id=None)` | At least one is required. Returns the number of rounds deleted. |
| `export(user_id)`, `stats(user_id=None)` | Plain data. |
| `flush(timeout=None)`, `retry_failed(user_id=None)`, `close()` | Wait for background work; requeue failed sessions; close the file. `Memory` is also a context manager. |

Errors: `OpmemError` is the base class. `ModelRequiredError` means `ask()` was called without a model.
`MissingApiKeyError` means the variable named by `api_key_env` is not set when a model call is made. A failed write-time
session is retried when the Memory is opened with a model, at most 3 times in all, and again on `retry_failed()`;
`stats()["errors"]` counts failures by error class.

If `api_key_env` names a variable that is not set when you create the `Memory`, a `UserWarning` is issued, sessions are
stored without model-written notes (no model call is attempted), and `stats()["warnings"]` says so. They are written
with the model the next time you open the `Memory` with the variable set.

## MCP server settings

A command-line flag wins over its environment variable, and a variable wins over the default.

| Flag | Environment variable | Default | Meaning |
|---|---|---|---|
| `--path FILE` | `OPMEM_PATH` | `<cwd>/.opmem/memory.db` | Store file. Beats the scope. |
| `--global` | none | off | Use `~/.opmem/global.db`. |
| `--scope project\|global` | `OPMEM_SCOPE` | `project` | Same choice as `--global`. |
| `--user ID` | `OPMEM_USER` | `default` | User id of this store. |
| `--model NAME` | `OPMEM_MODEL` | none | Enables the `ask` tool. Needs a base URL. |
| `--base-url URL` | `OPMEM_BASE_URL` | none | http or https endpoint. |
| `--api-key-env NAME` | `OPMEM_API_KEY_ENV` | none | Name of the key variable. An upper-case name; anything shaped like a key is refused and never printed. |
| `--embedder default\|hash` | `OPMEM_EMBEDDER` | `default` | `hash` is for tests only. |

The MCP server does not expose `request_extra`. Use the library for that.

Other environment variables:

| Variable | Effect |
|---|---|
| `FASTEMBED_CACHE_PATH` | Where the embedding model files are cached. Default: `%LOCALAPPDATA%\opmem\fastembed` on Windows, `~/.cache/opmem/fastembed` elsewhere. |
| `ORT_DISABLE_TELEMETRY` | opmem sets it to `1` (if unset) when imported, to switch off ONNX Runtime telemetry. |

The OpenAI SDK's own variables (`OPENAI_BASE_URL`, `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID`, `OPENAI_CUSTOM_HEADERS` and
similar) are ignored while the client is built, so nothing but what opmem passes reaches your endpoint.

## Choosing a model

Any OpenAI-compatible chat endpoint works. A model is used for two things: writing the save-time notes (one call per
session, in the background) and answering `ask`. Search and recall need no model.

### OpenRouter, with DeepSeek V4.1 Flash (recommended)

This is the model the published benchmark numbers used (see [BENCHMARKS.md](BENCHMARKS.md)).

```python
from opmem import Memory

mem = Memory(path="memory.db",
             model="deepseek/deepseek-v4.1-flash-1017",
             base_url="https://openrouter.ai/api/v1",
             api_key_env="OPENROUTER_API_KEY")
```

Set `OPENROUTER_API_KEY` in your environment. opmem reads it when it makes a call and never stores or logs it. If the
endpoint reports a cost per call, it is available as `ChatResult.cost`.

For provider routing, `request_extra` is passed as `extra_body`. With OpenRouter, for example:

```python
Memory(path="memory.db", model="deepseek/deepseek-v4.1-flash-1017", base_url="https://openrouter.ai/api/v1",
       api_key_env="OPENROUTER_API_KEY",
       request_extra={"provider": {"order": ["deepinfra"], "allow_fallbacks": False}})
```

Check your provider's documentation for what it accepts.

### Ollama

```python
Memory(path="memory.db", model="llama3.2", base_url="http://localhost:11434/v1")
```

No key is needed. Ollama's default context window is small, and `ask` sends long prompts (several thousand tokens):
start it with `OLLAMA_CONTEXT_LENGTH=16384`.

### vLLM, llama.cpp server, LM Studio, and others

Point `base_url` at the server's `/v1` endpoint and set `model` to the name it serves:

```python
Memory(path="memory.db", model="google/gemma-4-E4B-it", base_url="http://localhost:8000/v1")
```

A small open model works, but answers are less accurate than with a stronger one. See [MODES.md](MODES.md).

### Your own client

For tests, or to reuse a client you already have, pass any object with `chat(messages, max_tokens, *, role="")` that
returns an `opmem.llm.ChatResult`. `opmem.llm.FakeChat` scripts replies for tests.

## The embedder

By default, text is embedded with BAAI/bge-small-en-v1.5 through fastembed (ONNX) on CPU. The model files (about 65 MB)
are downloaded once, the first time something is embedded, and cached (see `FASTEMBED_CACHE_PATH` above). Document
vectors are stored in the SQLite file, so each text is embedded once. Texts longer than 2,000 characters are truncated
for embedding only; the stored text is complete.

To use another embedder, pass an object with `embed_docs` and `embed_query`. Vectors from different embedders are not
comparable; do not switch embedders on a store you keep. `opmem.embed.HashEmbedder` is a deterministic, low-quality
embedder for tests.

## Where data is stored

- Library: the `path` you pass (default `~/.opmem/default.db`). One SQLite file holds the rounds, notes, names and vectors.
- MCP server: see [INSTALL.md](INSTALL.md) for the path rule.
- The embedding model cache is separate (above).

The file format has a version number. A file written by an older opmem is upgraded when a newer opmem opens it, and the
older one cannot open it afterwards. A file written by a newer opmem is refused. Copy the file first if you want to keep
going back.

## Logging

- The library does not configure logging. It issues a Python `UserWarning` when `api_key_env` is unset.
- The MCP server uses the logger `opmem.mcp`. `opmem-mcp` sets it up to write to stderr at INFO level in the format
  `opmem-mcp: LEVEL message`. At start-up it logs the store path, the scope, whether a model is configured, and the
  embedder. Memory text and keys are never logged.
- Stdout is the MCP protocol channel and nothing else is written to it.

## Privacy

- No telemetry: no analytics, no update checks. opmem switches off ONNX Runtime's telemetry (on Windows ONNX Runtime may
  log one start-up event before it can be switched off).
- The network is used for two things only: the one-time embedding model download, and the model endpoint you configure,
  if any.
- With a model configured, your stored text is sent to that endpoint (for the notes and for `ask`). With no model, it
  never leaves your machine.
- An API key is read from the environment variable you name, at call time. It is not stored, logged or written to the
  database.
