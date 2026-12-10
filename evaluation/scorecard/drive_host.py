"""The Claude-Code path: a host model drives the MCP tools of an in-process `opmem.mcp_server` over a Memory with NO
model. Per session the host writes notes/names (prompted with INSTRUCTIONS and the `remember` description) and the
driver calls `remember` with them; per question the driver calls `recall(query, notes_limit=N)` and the host answers
from the recall text only (`--notes-limit`, default 30, the MCP default; the first
host row in our results used 10). Library model calls are asserted to be zero.

Fidelity notes (deliberate, documented in evaluation/README.md): the `remember` tool takes text and no timestamp, so each stored
round is prefixed with a `[Conversation date: ...]` line, which is what a real host would put in the text; every round
of a session is stored with its own `remember` call carrying the session's notes and names (exact repeats are skipped
by the library, names link to the rounds that mention them).
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path
from typing import Any

import anyio

from . import common as C

NOTES_MAX_TOKENS = 1536
ANSWER_MAX_TOKENS = 2048
NOTES_FORMAT = ('Reply with only a JSON object {"notes": [...], "names": [...]} holding the `notes` and `names` '
                'arguments you would pass to `remember` for the conversation below.')
ANSWER_SYSTEM = ("You answer questions about the user from the memory recall result you are given. Use only that "
                 "result; when it does not contain the answer, say so. Prefer the newer of two disagreeing quotes.")


class NoLibraryModel:
    """Stands in for the library's model on the host path: it counts calls and refuses them, so any library model call
    is measured (and stops the run) instead of being assumed away."""

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict], max_tokens: int, *, role: str = ""):
        self.calls += 1
        raise C.DriverError("the library made a model call on the host path")


def text_of(result: Any) -> str:
    return "\n".join(b.text for b in result.content)


def host_notes(host: C.LoggedChat, session_text: str, date: str) -> tuple[list[str], list[str]]:
    """Ask the host for the notes and names of a session; an unparseable reply gives none (the quotes still store)."""
    from opmem.llm import parse_json
    from opmem.mcp_server import DESC_REMEMBER, INSTRUCTIONS
    sys_ = f"{INSTRUCTIONS}\n\nTool `remember`: {DESC_REMEMBER}\nToday's date is {date}."
    r = host.chat([{"role": "system", "content": sys_},
                   {"role": "user", "content": f"{NOTES_FORMAT}\n\n{session_text}"}], NOTES_MAX_TOKENS, role="host_notes")
    d = parse_json(r.text) or {}
    pick = lambda k: [x for x in d.get(k, []) if isinstance(x, str)] if isinstance(d.get(k), list) else []
    return pick("notes")[:8], pick("names")[:25]


async def run_group(group: list[dict], host: C.LoggedChat, mem: Any, lib: NoLibraryModel,
                    meta: dict | None = None) -> list[dict]:
    from mcp.client import Client
    from opmem.mcp_server import build_server
    rows, per = [], []
    async with Client(build_server(mem, with_ask=False)) as c:
        for sid, date, origins in C.sessions_of(group[0]):
            m, t0 = host.mark(), time.perf_counter()
            body = "\n\n".join(o["text"] for o in origins)
            notes, names = host_notes(host, f"[Conversation date: {date}]\n{body}", date)
            for o in origins:
                r = await c.call_tool("remember", {"text": f"[Conversation date: {date}]\n{o['text']}", "session": sid,
                                                   "notes": notes, "names": names})
                if r.is_error:
                    raise RuntimeError("remember failed")
                if lib.calls:
                    raise C.DriverError("the library made a model call on the host path")
            u = host.since(m)
            per.append({"session": sid, "calls": u["n_calls"], "tokens_in": u["tokens_in"],
                        "tokens_out": u["tokens_out"], "usd": u["usd"], "seconds": time.perf_counter() - t0})
        stats = mem.stats()
        if stats["notes_by_source"]["model"] or lib.calls:
            raise C.DriverError("a library model call wrote notes on the host path")
        write = {"sessions": len(per), "calls": sum(p["calls"] for p in per),
                 "tokens_in": sum(p["tokens_in"] for p in per), "tokens_out": sum(p["tokens_out"] for p in per),
                 "usd": sum(p["usd"] for p in per), "seconds": sum(p["seconds"] for p in per), "per_session": per,
                 "failed_sessions": stats.get("failed", 0), "errors": stats.get("errors", {}),
                 "notes": stats.get("notes", 0), "storage_bytes": None, "history_tokens": C.history_tokens(group[0]),
                 "storage_bytes_per_1k_tokens": None, "rounds_exact": True}
        for k, item in enumerate(group):
            m, t0 = host.mark(), time.perf_counter()
            rec = await c.call_tool("recall", {"query": item["question"],
                                               "notes_limit": (meta or {}).get("notes_limit", 30)})
            recall_text = text_of(rec)
            ans = host.chat([{"role": "system", "content": ANSWER_SYSTEM},
                             {"role": "user", "content": f"Today's date: {item['question_date']}\n\nMemory recall "
                              f"result:\n{recall_text}\n\nQuestion: {item['question']}"}],
                            ANSWER_MAX_TOKENS, role="host_answer")
            lat = time.perf_counter() - t0
            row = C.row_base(item, "host-recall", "recall-only", ans.text.strip(), lat, host.since(m), meta)
            row.update({"recall_tokens_chars4": len(recall_text) / 4, "recall_tokens_host": ans.tokens_in,
                        "library_model_calls": lib.calls, "write": write if k == 0 else None})
            rows.append(row)
    if lib.calls:
        raise C.DriverError("the library made a model call on the host path")
    return rows


def process_group(group: list[dict], *, make_host: Any, embedder: Any, meta: dict | None = None) -> list[dict]:
    from opmem import Memory
    host = make_host()
    with tempfile.TemporaryDirectory() as tmp:
        lib = NoLibraryModel()
        mem = Memory(str(Path(tmp) / "m.db"), model=lib, embedder=embedder)
        try:
            return anyio.run(run_group, group, host, mem, lib, meta)
        finally:
            mem.close()


def main(argv: list[str] | None = None, *, host_chat: Any = None, embedder: Any = None,
         items: list[dict] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    C.add_common_args(p, host=True)
    p.add_argument("--notes-limit", type=int, default=30, choices=range(0, 31), metavar="0..30",
                   help="recall notes_limit per question (default 30, the MCP default)")
    a = p.parse_args(argv)
    prices = C.load_prices(a.prices)
    tracker = C.make_tracker(a.max_usd, a.out, a.calls_log)
    meta = {"concurrency": a.concurrency, "model": a.host_model, "notes_limit": a.notes_limit}
    inner = host_chat or C.make_inner_chat(a.host_base_url or a.base_url, a.host_model, a.host_api_key_env or a.api_key_env,
                                           a.host_request_extra)
    sink = C.calls_sink(a.calls_log)
    its = items if items is not None else C.load_items(a)
    return C.run_groups(C.group_items(its), a.out, lambda g: process_group(
        g, embedder=embedder, meta=meta, make_host=lambda: C.LoggedChat(inner, tracker, prices["host"], "host", sink)),
        tracker, a.concurrency, meta)


if __name__ == "__main__":
    print(main())
