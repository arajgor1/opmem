# Installing the MCP server

`opmem-mcp` gives an AI tool a long-term memory over the Model Context Protocol (MCP), on stdio. It has four tools,
`remember`, `recall`, `forget` and `stats`, plus `ask` if you configure a model. It needs no model and no API key.
Memories live in one SQLite file on your machine.

## 1. Install the package

You need Python 3.10 or newer. `pip install opmem` will work once the package is published. Until then, install from
source or from a wheel.

From a clone of this repository:

```
pip install .
opmem-mcp --help
```

From a wheel file:

```
pip install path/to/opmem-0.1.0a2-py3-none-any.whl
opmem-mcp --help
```

Some tools need the full path of the command. Find it with `Get-Command opmem-mcp` (PowerShell), `where opmem-mcp`
(cmd) or `which opmem-mcp` (macOS, Linux).

The embedding model (BAAI/bge-small-en-v1.5, about 65 MB) is downloaded the first time you `remember` something, and
then cached in one per-user folder: the folder named by `FASTEMBED_CACHE_PATH` if that variable is set, else
`%LOCALAPPDATA%\opmem\fastembed` on Windows and `~/.cache/opmem/fastembed` on macOS and Linux. The first `remember`
can take a while and needs internet once. After that everything runs locally.

## 2. Where the memories are stored

The rule, in this order. An explicit path wins over the scope.

1. `--path FILE` or `OPMEM_PATH=FILE`: exactly that file. A relative path is relative to the folder the host starts the
   server in.
2. `--global` (or `--scope global`, or `OPMEM_SCOPE=global`): the one store `~/.opmem/global.db`, shared by every
   project.
3. Otherwise one store per project: `<folder the host starts the server in>/.opmem/memory.db`. Add `.opmem/` to
   `.gitignore`.

Flags beat environment variables. The store folder is created if it is missing. Nothing is written outside it, except
the embedding model cache above.

Some hosts (Claude Desktop) do not start the server in your project folder. For them, set `OPMEM_PATH` or use
`--global`.

## 3. Add it to your tool

### Claude Code

Options go before the server name:

```
claude mcp add opmem -- opmem-mcp
claude mcp add --scope project opmem -- opmem-mcp
claude mcp add --scope user opmem -- opmem-mcp --global
claude mcp add --env OPMEM_PATH=/full/path/memory.db opmem -- opmem-mcp
```

The first is this project only (scope local). The second is shared with your team through `.mcp.json`. The third is
one global store for all your projects. The fourth is an exact file. Check with `claude mcp list`.

A project `.mcp.json` example is in [examples/claude_code_mcp.json](../examples/claude_code_mcp.json).

### Claude Desktop

Edit `claude_desktop_config.json` (Windows: `%APPDATA%\Claude\claude_desktop_config.json`; macOS:
`~/Library/Application Support/Claude/claude_desktop_config.json`), then restart the app:

```json
{
  "mcpServers": {
    "opmem": {
      "command": "opmem-mcp",
      "args": ["--global"]
    }
  }
}
```

For an exact file instead of `--global`, remove `args` and add `"env": { "OPMEM_PATH": "C:\\Users\\you\\.opmem\\desktop.db" }`
on Windows, or `"env": { "OPMEM_PATH": "/Users/you/.opmem/desktop.db" }` on macOS. Use the full path of `opmem-mcp` as
`command` if the app cannot find it. The same file is in
[examples/claude_desktop_config.json](../examples/claude_desktop_config.json).

### Cursor

Project file `.cursor/mcp.json` (or `~/.cursor/mcp.json` for all projects):

```json
{
  "mcpServers": {
    "opmem": {
      "command": "opmem-mcp",
      "args": [],
      "env": { "OPMEM_PATH": "${workspaceFolder}/.opmem/memory.db" }
    }
  }
}
```

### Other MCP clients

`opmem-mcp` speaks MCP over stdio. Any client that can start a command and talk to it over stdin and stdout can use it:
give it the command `opmem-mcp` (full path if needed), the arguments from the table in section 6, and the environment
variables you want. Logs go to stderr; stdout carries only the protocol.

## 4. The tools

The server has one user id per store (`default`; change it with `--user` or `OPMEM_USER`).

| Tool | Arguments | What it does |
|---|---|---|
| `remember` | `text`, `session`, `tags`, `notes`, `names` | Stores `text` verbatim. `session` groups related items (a new id is made if you omit it). `tags` are labels stored with the text. `notes` (0 to 8 one-line notes about the user, with dates) and `names` (up to 25 specific people, places, products, dates, numbers, copied exactly) are the host's own write-time record; the tool description asks the host model to write them. Returns the new memory ids and the session id. |
| `recall` | `query`, `limit` (1 to 100, default 10), `mode` (`fast` or `keyword`, default `fast`), `notes_limit` (0 to 30, default 30) | Returns exact stored quotes, each with memory id, session and timestamp, then up to `notes_limit` stored notes ranked for the query. Read-only. |
| `forget` | `memory_id`, `session`, `all` | Deletes permanently. Give exactly one of: `memory_id` (one item), `session` (a whole session) or `all=true` (everything in this store for this user). With no argument, or more than one, nothing is deleted. |
| `stats` | none | Counts of sessions, memory items and notes, and how many are still being processed. Read-only. |
| `ask` | `question`, `mode` (`fast`, `fast-max` or `deep`, default `fast`) | Only present when a model is configured. Answers from the stored memories and returns the answer with the exact quotes it used. |

`remember` takes no timestamp. It stores the time of the call. If you import old conversations, write their date in the
text. (The library's `Memory.add(timestamp=...)` does accept one.)

Deleting one item with `forget(memory_id=...)` keeps the session's notes only when the host wrote them (the `remember`
path), because they may still quote it. If a model in the library wrote the notes, the session is re-processed after the
deletion and its notes are written again. Delete the session to remove its notes.

## 5. Optional: a model for the `ask` tool

`ask` appears only when a model endpoint is configured (a model name and a base URL). Any OpenAI-compatible endpoint
works. With a local model through Ollama:

```
ollama pull llama3.2
claude mcp add --env OPMEM_MODEL=llama3.2 --env OPMEM_BASE_URL=http://localhost:11434/v1 opmem -- opmem-mcp
```

In a JSON config:

```json
"env": { "OPMEM_MODEL": "llama3.2", "OPMEM_BASE_URL": "http://localhost:11434/v1" }
```

Ollama's default context window is small and `ask` sends long prompts. Start Ollama with a larger window, for example
`OLLAMA_CONTEXT_LENGTH=16384 ollama serve`.

A hosted endpoint that needs a key, for example OpenRouter:

```
claude mcp add --env OPMEM_MODEL=deepseek/deepseek-v4.1-flash-1017 \
  --env OPMEM_BASE_URL=https://openrouter.ai/api/v1 \
  --env OPMEM_API_KEY_ENV=OPENROUTER_API_KEY opmem -- opmem-mcp
```

`OPMEM_API_KEY_ENV` is the NAME of the variable that holds the key (an upper-case name such as `OPENROUTER_API_KEY`).
Put that variable in the environment the host gives the server. A value that looks like a key, not a name, is rejected
and never printed. The key itself is never stored or logged. With a model configured, opmem sends your stored text to
that endpoint, so choose it accordingly. See [CONFIGURATION.md](CONFIGURATION.md).

Note: in Claude Code you do not need this for good recall. Claude writes the notes when it calls `remember`. A model is
only needed for the `ask` tool, or to have a model write notes for text stored without any.

## 6. Command-line flags and environment variables

A flag, when given, wins over its variable.

| Flag | Variable | Meaning |
|---|---|---|
| `--path FILE` | `OPMEM_PATH` | Store file. |
| `--global` | none | Use `~/.opmem/global.db`. |
| `--scope project\|global` | `OPMEM_SCOPE` | Same choice as `--global`. |
| `--user ID` | `OPMEM_USER` | User id of this store. Default `default`. |
| `--model NAME` | `OPMEM_MODEL` | Model name for `ask`. |
| `--base-url URL` | `OPMEM_BASE_URL` | OpenAI-compatible endpoint (http or https). Required with a model. |
| `--api-key-env NAME` | `OPMEM_API_KEY_ENV` | Name of the environment variable that holds the key. |
| `--embedder default\|hash` | `OPMEM_EMBEDDER` | `hash` is a low-quality offline embedder for tests only. |

## 7. Testing without downloads

`--embedder hash` (or `OPMEM_EMBEDDER=hash`) swaps the embedding model for a hashed bag of words. It needs no download,
but retrieval quality is low. It is for tests and offline smoke checks only. Do not use it on a store you keep: vectors
made by different embedders are not comparable.

## 8. Forgetting and uninstalling

- In chat: ask the assistant to call `forget` with a `memory_id`, a `session`, or `all=true`. Deletion is permanent and
  the file is vacuumed.
- Remove everything stored: delete the store file or the `.opmem/` folder (`~/.opmem/` for the global store), and the
  embedding cache folder named in section 1.
- Remove the server: `claude mcp remove -s user|project|local opmem` (the scope you added it with; for project scope
  also delete the entry in `.mcp.json`), or delete the `opmem` entry from the JSON file. Then `pip uninstall opmem`.
