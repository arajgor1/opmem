# Examples

Install the package first (see [docs/QUICKSTART.md](../docs/QUICKSTART.md)): `pip install .` from the repository root.

| File | What it shows | Needs |
|---|---|---|
| [library_quickstart.py](library_quickstart.py) | Store, search, recall, forget and export, with notes written by you. | Nothing. No model, no key. Downloads the embedding model (about 65 MB) once. |
| [ask_openrouter_deepseek.py](ask_openrouter_deepseek.py) | `ask` with DeepSeek V4.1 Flash through OpenRouter. | `OPENROUTER_API_KEY` in your environment. Your text is sent to OpenRouter. |
| [ask_ollama.py](ask_ollama.py) | `ask` with a local model through Ollama. | Ollama running, with `llama3.2` pulled. |
| [claude_code_mcp.json](claude_code_mcp.json) | A project `.mcp.json` for Claude Code. Copy it to your project root. | `opmem-mcp` on your `PATH`. |
| [claude_desktop_config.json](claude_desktop_config.json) | The Claude Desktop entry, using one global store. | `opmem-mcp` on your `PATH` (use its full path otherwise). |

The scripts keep their memory in a temporary folder and delete it when they finish. Change `path=` to keep it.

The one-line alternative to `claude_code_mcp.json` is `claude mcp add opmem -- opmem-mcp`. More options, including
Cursor and a model for `ask`, are in [docs/INSTALL.md](../docs/INSTALL.md).
