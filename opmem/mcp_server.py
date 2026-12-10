"""`opmem-mcp`: the opmem memory as an MCP server over stdio (official MCP Python SDK).

Tools: remember, recall, forget, stats and, only when a model endpoint is configured, ask. One user id per store
("default"). Stdout is the protocol channel: this module never prints, logs go to stderr, neither memory text nor keys
are ever logged. The `Memory` (whose background worker may print) is opened inside the server lifespan, after the SDK's
stdio transport has diverted fd 1 to stderr, so nothing it prints reaches the protocol. Closing the server closes the `Memory`, which finishes the background worker.
"""
from __future__ import annotations

import logging
import sqlite3
import sys
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any, Callable, Literal, Sequence
from urllib.parse import urlsplit, urlunsplit

import anyio
import httpx
import openai
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from . import __version__
from .config import ConfigError, ServerConfig, resolve_config
from .embed import HashEmbedder
from .memory import Memory, OpmemError

log = logging.getLogger("opmem.mcp")

INSTRUCTIONS = (
    "Long-term memory for this user. Call `remember` to store a fact, preference or decision verbatim; call `recall` "
    "before answering questions that may depend on earlier conversations. Recalled items are exact stored quotes with "
    "their date; when two quotes disagree, prefer the newer one. `forget` deletes permanently. When you call `remember`, "
    "also write `notes` and `names` as the tool describes; they make later recall much better.")

DESC_REMEMBER = ("Store text verbatim in long-term memory. Returns the new memory ids and the session id; pass the same "
                 "`session` to group related notes. Also pass `notes`: 3 to 5 one-line notes about the user from this "
                 "text (fewer if trivial). Each note is a fact, event, preference, plan or change about the user, with "
                 "its date if known (resolve \"yesterday\" or \"last week\" against today's date). Pass `names`: the most "
                 "specific people, places, organisations, products, dates and numbers mentioned, copied exactly.")
DESC_RECALL = ("Find stored memories relevant to a query. Returns exact quotes, each with its memory id, session and "
               "timestamp, then up to `notes_limit` (default 30) stored notes ranked for the query. Read-only.")
DESC_FORGET = ("Permanently delete memories. Give exactly one of `memory_id` (one item), `session` (a whole session) or "
               "`all=true` (EVERYTHING in this store for this user). With no argument, or with more than one, nothing is "
               "deleted. Deleting one item keeps the notes written for its session (they may still quote it); delete "
               "the session to remove them.")
DESC_STATS = "Counts of stored sessions, memory items and notes, and how many are still being processed. Read-only."
DESC_ASK = ("Answer a question from the stored memories with the configured model. Returns the answer and the exact "
            "quotes it used.")


def _result(text: str, data: dict[str, Any]) -> CallToolResult:
    """A tool result that carries readable text for the host model and the same facts as structured content."""
    return CallToolResult(content=[TextContent(text=text)], structured_content=data)


async def _run(fn, endpoint: str | None = None):
    """Run a blocking library call off the event loop. Expected errors become tool errors the host model can read;
    model-endpoint failures name the endpoint URL and the HTTP status only (never headers, bodies or keys). Any other
    exception stays on the server and the model sees a generic message."""
    try:
        return await anyio.to_thread.run_sync(fn)
    except (ValueError, OpmemError) as e:
        raise ToolError(str(e)) from None
    except openai.APITimeoutError:
        raise ToolError(f"model endpoint {endpoint} timed out") from None
    except openai.APIConnectionError:
        raise ToolError(f"model endpoint {endpoint} unreachable") from None
    except openai.APIStatusError as e:
        raise ToolError(f"model endpoint {endpoint} returned HTTP status {e.status_code}") from None
    except httpx.HTTPError:
        raise ToolError(f"model endpoint {endpoint} failed") from None


NOTES_HEADER = "Notes (written when stored; check against the quotes):"


def _format_notes(notes: list[dict]) -> str:
    """The notes block after the quotes of a recall ('' when there are none)."""
    if not notes:
        return ""
    return NOTES_HEADER + "\n" + "\n".join(f"- ({n['session']}, {n['timestamp']}) {n['text']}" for n in notes)


def _format_hits(query_label: str, hits: list[dict]) -> str:
    if not hits:
        return f"No stored memories matched {query_label}."
    lines = [f"{len(hits)} stored memories for {query_label} (verbatim quotes, best first):"]
    for i, h in enumerate(hits, 1):
        lines.append(f"\n[{i}] memory_id={h['source_id']} session={h['session']} time={h['timestamp']}")
        lines.append(h["quote"])
    return "\n".join(lines)


def safe_endpoint(url: str | None) -> str | None:
    """`url` without userinfo and query string or fragment, for error messages."""
    if not url:
        return url
    p = urlsplit(url)
    host = p.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    netloc = host + (f":{p.port}" if p.port else "") if p.hostname else p.netloc.rsplit("@", 1)[-1]
    return urlunsplit((p.scheme, netloc, p.path, "", ""))


def build_server(memory: Memory | Callable[[], Memory], user_id: str = "default", endpoint: str | None = None,
                 with_ask: bool | None = None, lifespan: Any = None) -> MCPServer:
    """An MCP server over `memory`, or over a getter that returns it once it exists (see `main`: the Memory is then
    opened in the server lifespan). The `ask` tool is registered only if the memory has a model (`with_ask` says so
    when a getter is given). `endpoint` is the model's base URL, named in endpoint errors without userinfo or query."""
    get: Callable[[], Memory] = memory if callable(memory) else (lambda: memory)
    if with_ask is None:
        with_ask = not callable(memory) and memory.chat is not None
    endpoint = safe_endpoint(endpoint)
    server = MCPServer("opmem", instructions=INSTRUCTIONS, version=__version__, lifespan=lifespan)

    @server.tool(description=DESC_REMEMBER, annotations=ToolAnnotations(title="Remember", read_only_hint=False,
                                                                        destructive_hint=False))
    async def remember(
        text: Annotated[str, Field(description="The text to store, kept verbatim.")],
        session: Annotated[str | None, Field(description="Optional session id to group related notes.")] = None,
        tags: Annotated[list[str] | None, Field(description="Optional labels stored with the text.")] = None,
        notes: Annotated[list[str] | None, Field(
            description="0 to 8 one-line notes about the user from this text (facts, events, preferences, plans, changes, with dates).")] = None,
        names: Annotated[list[str] | None, Field(
            description="Up to 25 specific names (people, places, organisations, products, dates, numbers), copied exactly.")] = None,
    ) -> CallToolResult:
        sid = session or uuid.uuid4().hex
        meta = {"tags": [str(t) for t in tags]} if tags else None
        ids = await _run(lambda: get().add(text, user_id, session_id=sid, metadata=meta, notes=notes, names=names))
        if not ids:
            raise ToolError("nothing to remember: the text is empty")
        return _result(f"Stored {len(ids)} memory item(s), ids {ids}, session {sid}.", {"ids": ids, "session": sid})

    @server.tool(description=DESC_RECALL, annotations=ToolAnnotations(title="Recall", read_only_hint=True))
    async def recall(
        query: Annotated[str, Field(description="What to look for, in natural language.")],
        limit: Annotated[int, Field(description="Maximum number of quotes, 1 to 100.")] = 10,
        mode: Annotated[Literal["fast", "keyword"], Field(
            description="'fast' (default): retrieval plus the memory's index of names and notes; 'keyword': exact-word search.")] = "fast",
        notes_limit: Annotated[int, Field(description="Maximum number of notes after the quotes, 0 to 30 (default 30).")] = 30,
    ) -> CallToolResult:
        if not query.strip():
            raise ToolError("query must not be empty")
        if not 1 <= limit <= 100:
            raise ToolError("limit must be between 1 and 100")
        if not 0 <= notes_limit <= 30:
            raise ToolError("notes_limit must be between 0 and 30")
        both = await _run(lambda: get().recall(query, user_id, limit=limit, notes_limit=notes_limit, mode=mode))
        raw, found = both["results"], both["notes"]
        hits = [{"quote": h["quote"], "source_id": h["source_id"], "session": h.get("session", h.get("session_id")),
                 "timestamp": h["timestamp"], "score": h["score"]} for h in raw]
        notes = [{"text": n["text"], "session": n["session"], "timestamp": n["timestamp"], "source": n["source"]}
                 for n in found]
        block = _format_notes(notes)
        return _result(_format_hits("this query", hits) + ("\n\n" + block if block else ""),
                       {"results": hits, "notes": notes})

    @server.tool(description=DESC_FORGET, annotations=ToolAnnotations(title="Forget", read_only_hint=False,
                                                                      destructive_hint=True))
    async def forget(
        session: Annotated[str | None, Field(description="Delete every item of this session id.")] = None,
        memory_id: Annotated[int | None, Field(description="Delete the one item with this memory id.")] = None,
        all: Annotated[bool, Field(description="True deletes EVERYTHING in this store for this user.")] = False,
    ) -> CallToolResult:
        chosen = sum([session is not None, memory_id is not None, bool(all)])
        if chosen != 1:
            raise ToolError("nothing deleted: give exactly one of memory_id, session, or all=true "
                            "(all=true deletes every memory of this store)")
        n = await _run(lambda: get().forget(user_id, session_id=session, memory_id=memory_id))
        what = "everything" if all else (f"session {session}" if session is not None else f"memory {memory_id}")
        return _result(f"Deleted {n} memory item(s) ({what}).", {"deleted": n})

    @server.tool(description=DESC_STATS, annotations=ToolAnnotations(title="Stats", read_only_hint=True))
    async def stats() -> CallToolResult:
        s = await _run(lambda: get().stats(user_id))
        text = ", ".join(f"{k}={v}" for k, v in s.items())
        return _result(f"Memory store: {text}", s)

    if with_ask:
        @server.tool(description=DESC_ASK, annotations=ToolAnnotations(title="Ask", read_only_hint=True))
        async def ask(
            question: Annotated[str, Field(description="The question to answer from stored memories.")],
            mode: Annotated[Literal["fast", "fast-max", "deep"], Field(
                description="'fast' (default): retrieval plus the memory's index of names and notes, one model call (two when the first answer names something missing); 'fast-max': fast with more notes in the prompt, costlier; 'deep': reads more of the history, slower.")] = "fast",
        ) -> CallToolResult:
            if not question.strip():
                raise ToolError("question must not be empty")
            r = await _run(lambda: get().ask(question, user_id, mode=mode), endpoint)
            cites = [{"quote": c["quote"], "source_id": c["source_id"], "session": c["session"],
                      "timestamp": c["timestamp"]} for c in r["citations"]]
            text = f"{r['answer']}\n\n{_format_hits('this question', cites) if cites else 'No supporting quotes.'}"
            return _result(text, {"answer": r["answer"], "citations": cites, "mode": r["mode"], "design": r["design"],
                                  "config": r["config"]})

    return server


def open_memory(cfg: ServerConfig) -> Memory:
    """The `Memory` for a resolved configuration (creates the store folder)."""
    cfg.path.parent.mkdir(parents=True, exist_ok=True)
    return Memory(str(cfg.path), model=cfg.model, base_url=cfg.base_url, api_key_env=cfg.api_key_env,
                  embedder=HashEmbedder() if cfg.embedder == "hash" else None)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of `opmem-mcp`: serve over stdio until the host closes the pipe, then close the store."""
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="opmem-mcp: %(levelname)s %(message)s")
    try:
        cfg = resolve_config(sys.argv[1:] if argv is None else argv)
    except ConfigError as e:
        print(f"opmem-mcp: configuration error: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    holder: list[Memory] = []
    failure: list[Exception] = []          # the store could not be opened (the SDK may wrap the error in a group)

    @asynccontextmanager
    async def lifespan(_server: Any):
        try:
            memory = await anyio.to_thread.run_sync(lambda: open_memory(cfg))
        except (OSError, sqlite3.Error) as e:
            failure.append(e)
            raise
        holder.append(memory)
        log.info("store %s (%s), model %s, embedder %s", cfg.path, cfg.scope, "yes" if cfg.model else "none",
                 cfg.embedder)
        try:
            yield None
        finally:
            await anyio.to_thread.run_sync(memory.close)

    server = build_server(lambda: holder[0], cfg.user_id, cfg.base_url, with_ask=cfg.model is not None,
                          lifespan=lifespan)
    try:
        server.run("stdio")
    except Exception:
        if not failure:
            raise
        e = failure[0]
        print(f"opmem-mcp: cannot open the store: {getattr(e, 'strerror', None) or type(e).__name__} "
              f"({getattr(e, 'filename', None) or 'unknown path'})", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
