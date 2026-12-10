"""Configuration of `opmem-mcp`: command-line flags over environment variables over defaults.

Environment variables: OPMEM_PATH (store file), OPMEM_SCOPE (`project` or `global`), OPMEM_MODEL, OPMEM_BASE_URL,
OPMEM_API_KEY_ENV (the NAME of the variable that holds the key, never the key), OPMEM_USER (user id of the store),
OPMEM_EMBEDDER (`default` or `hash`). A flag, when given, wins over its variable.

Store location, in this order of precedence: an explicit path (`--path` or OPMEM_PATH, whatever the scope) > the global
scope (`--global`, `--scope global` or OPMEM_SCOPE=global) > the project store. The global store is
`~/.opmem/global.db`; the project store is `<cwd>/.opmem/memory.db`.
Nothing here reads, prints or stores a key.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import urlsplit

PROJECT_REL = Path(".opmem") / "memory.db"
GLOBAL_REL = Path(".opmem") / "global.db"
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
_NAME_MSG = "OPMEM_API_KEY_ENV must name an environment variable"
_URL_MSG = "OPMEM_BASE_URL is not a valid http(s) URL"


def _is_http_url(v: str) -> bool:
    """True for a parseable http or https URL with a host and, if given, a valid port."""
    try:
        p = urlsplit(v)
        _ = p.port
    except ValueError:
        return False
    return p.scheme in ("http", "https") and bool(p.hostname)


def _is_env_var_name(v: str) -> bool:
    """An upper-case variable name; real key formats contain lower-case letters or '-',
    which the pattern excludes; long digit-bearing strings without '_' are rejected too."""
    if not _ENV_NAME.match(v):
        return False
    return not (len(v) >= 32 and "_" not in v and any(c.isdigit() for c in v))


class ConfigError(ValueError):
    """The server was configured inconsistently. Messages never contain the offending value of a secret-like field."""


@dataclass(frozen=True)
class ServerConfig:
    """Resolved configuration. `api_key_env` is a variable name; the key is read by the library at call time."""
    path: Path
    scope: str                      # "project", "global" or "explicit" (a path was given)
    user_id: str = "default"
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    embedder: str = "default"       # "default" (fastembed bge-small) or "hash" (tests/offline only)


def build_parser() -> argparse.ArgumentParser:
    """The `opmem-mcp` command line."""
    p = argparse.ArgumentParser(prog="opmem-mcp", description="opmem memory server (MCP over stdio)")
    p.add_argument("--path", help="store file (env OPMEM_PATH); default <cwd>/.opmem/memory.db")
    p.add_argument("--global", dest="global_scope", action="store_true",
                   help="use the one global store ~/.opmem/global.db (env OPMEM_SCOPE=global)")
    p.add_argument("--scope", choices=["project", "global"], help="same as OPMEM_SCOPE")
    p.add_argument("--user", help="user id of this store (env OPMEM_USER, default 'default')")
    p.add_argument("--model", help="model name for the optional ask tool (env OPMEM_MODEL)")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint URL (env OPMEM_BASE_URL)")
    p.add_argument("--api-key-env", help="NAME of the environment variable holding the key (env OPMEM_API_KEY_ENV)")
    p.add_argument("--embedder", choices=["default", "hash"],
                   help="'hash' is a low-quality offline embedder for tests only (env OPMEM_EMBEDDER)")
    return p


def resolve_config(argv: Sequence[str] = (), env: Mapping[str, str] | None = None, cwd: Path | None = None,
                   home: Path | None = None) -> ServerConfig:
    """Resolve the configuration from flags `argv`, the environment `env`, the working folder and the home folder."""
    import os
    env = os.environ if env is None else env
    cwd = Path.cwd() if cwd is None else Path(cwd)
    home = Path.home() if home is None else Path(home)
    a = build_parser().parse_args(list(argv))

    def pick(flag: str | None, var: str) -> str | None:
        v = flag if flag is not None else env.get(var)
        return v.strip() if v and v.strip() else None

    scope = "global" if a.global_scope else (pick(a.scope, "OPMEM_SCOPE") or "project").lower()
    if scope not in ("project", "global"):
        raise ConfigError("OPMEM_SCOPE must be 'project' or 'global'")
    explicit = pick(a.path, "OPMEM_PATH")
    if explicit:
        p = Path(explicit).expanduser()
        path, scope = (p if p.is_absolute() else cwd / p), "explicit"
    else:
        path = home / GLOBAL_REL if scope == "global" else cwd / PROJECT_REL

    model, base_url = pick(a.model, "OPMEM_MODEL"), pick(a.base_url, "OPMEM_BASE_URL")
    key_env = pick(a.api_key_env, "OPMEM_API_KEY_ENV")
    if key_env is not None and not _is_env_var_name(key_env):
        raise ConfigError(_NAME_MSG)
    if base_url is not None and not _is_http_url(base_url):
        raise ConfigError(_URL_MSG)
    if model and not base_url:
        raise ConfigError("a model needs OPMEM_BASE_URL / --base-url (for example http://localhost:11434/v1 for Ollama)")
    embedder = (pick(a.embedder, "OPMEM_EMBEDDER") or "default").lower()
    if embedder not in ("default", "hash"):
        raise ConfigError("OPMEM_EMBEDDER must be 'default' or 'hash'")
    return ServerConfig(path=path, scope=scope, user_id=pick(a.user, "OPMEM_USER") or "default", model=model,
                        base_url=base_url if model else None, api_key_env=key_env if model else None,
                        embedder=embedder)
