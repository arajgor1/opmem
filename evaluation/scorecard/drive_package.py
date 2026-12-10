"""Drive the shipped `opmem.Memory` write path and `ask` on benchmark items (modes fast, fast-max, deep, and the lexical
fallback with --no-write-model). One Memory per LongMemEval item; one per LoCoMo conversation (written once, all its
questions asked). See evaluation/README.md.
"""
from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from . import common as C

EXPECTED_CONFIG = {"fast": "fast", "fast-max": "fast-max", "deep": "deep"}


def db_bytes(path: str | Path) -> int:
    """Size of the SQLite file plus its WAL/journal side files."""
    p = str(path)
    return sum(os.path.getsize(p + s) for s in ("", "-wal", "-shm", "-journal") if os.path.exists(p + s))


def write_history(mem: Any, chat: C.LoggedChat, item: dict, path: str) -> dict:
    """Add every session once (the package's own write path writes the notes), flushing after each so its calls,
    tokens, dollars and seconds are its own; then retry failed sessions up to the package's attempt cap. Returns the
    write record (retry spend is a `_retry` entry in per_session)."""
    from opmem.store import MAX_ATTEMPTS
    per, exact = [], True
    for sid, date, origins in C.sessions_of(item):
        msgs, ok = C.session_messages(item["bench"], origins)
        exact &= ok
        m, t0 = chat.mark(), time.perf_counter()
        mem.add(msgs, session_id=sid, timestamp=C.parse_session_date(date))
        mem.flush()
        u = chat.since(m)
        per.append({"session": sid, "calls": u["n_calls"], "tokens_in": u["tokens_in"], "tokens_out": u["tokens_out"],
                    "usd": u["usd"], "seconds": time.perf_counter() - t0})
    n_sessions = len(per)
    m, t0 = chat.mark(), time.perf_counter()
    for _ in range(MAX_ATTEMPTS):
        if not mem.stats()["failed"]:
            break
        mem.retry_failed()
        mem.flush()
    if chat.mark() > m:
        u = chat.since(m)
        per.append({"session": "_retry", "calls": u["n_calls"], "tokens_in": u["tokens_in"],
                    "tokens_out": u["tokens_out"], "usd": u["usd"], "seconds": time.perf_counter() - t0})
    return summarize_write(per, mem.stats(), exact, db_bytes(path), C.history_tokens(item), n_sessions)


def summarize_write(per: list[dict], stats: dict, exact: bool, storage: int | None, hist_tokens: float,
                    n_sessions: int | None = None) -> dict:
    return {"sessions": len(per) if n_sessions is None else n_sessions, "calls": sum(p["calls"] for p in per),
            "tokens_in": sum(p["tokens_in"] for p in per), "tokens_out": sum(p["tokens_out"] for p in per),
            "usd": sum(p["usd"] for p in per), "seconds": sum(p["seconds"] for p in per), "per_session": per,
            "failed_sessions": stats.get("failed", 0), "errors": stats.get("errors", {}),
            "notes": stats.get("notes", 0), "storage_bytes": storage, "history_tokens": hist_tokens,
            "storage_bytes_per_1k_tokens": (storage / (hist_tokens / 1000) if storage and hist_tokens else None),
            "rounds_exact": exact}


def process_group(group: list[dict], *, mode: str, no_write_model: bool, make_chat: Callable[[], C.LoggedChat],
                  embedder: Any, tracker: C.SpendTracker, meta: dict | None = None) -> list[dict]:
    """Rows for one group (one LongMemEval question, or one LoCoMo conversation's questions). A session still failed
    after the retries gives error rows (reason write_failed); an answer from another design than the requested mode
    gives an error row (reason mode_fallback) that keeps the prediction for inspection."""
    from opmem import Memory
    chat = make_chat()
    rows: list[dict] = []
    want = "fast-lex" if no_write_model else EXPECTED_CONFIG[mode]
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "m.db")
        mem = Memory(path, model=None if no_write_model else chat, embedder=embedder)
        try:
            if no_write_model:
                mem.chat = chat                      # the model is used for ask only: sessions stay without notes
            write = write_history(mem, chat, group[0], path)
            if write["failed_sessions"]:
                if tracker.refused:                  # a failure caused by the cap is not a result
                    raise C.SpendCapReached("the cap stopped the write phase")
                return [C.error_row(it, "write_failed", meta, write=write if k == 0 else None)
                        for k, it in enumerate(group)]
            for k, item in enumerate(group):
                m, t0 = chat.mark(), time.perf_counter()
                res = mem.ask(item["question"], mode=mode, question_date=item["question_date"])
                lat = time.perf_counter() - t0
                row = C.row_base(item, res["design"], res["config"], res["answer"], lat, chat.since(m), meta)
                row["config_expected"] = want
                if res["config"] != want or (no_write_model and res["design"] != "FAST-B-lex"):
                    row.update({"status": "error", "error": "mode_fallback", "reason": "mode_fallback"})
                row["write"] = write if k == 0 else None
                rows.append(row)
        finally:
            mem.close()
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    C.add_common_args(p)
    p.add_argument("--mode", choices=["fast", "fast-max", "deep"], default="fast")
    p.add_argument("--no-write-model", action="store_true",
                   help="lexical fallback row: sessions are stored without model notes; the model is used for ask only")
    return p


def main(argv: list[str] | None = None, *, inner_chat: Any = None, embedder: Any = None,
         items: list[dict] | None = None) -> dict:
    """`inner_chat`, `embedder` and `items` are injected by tests; a real run builds them from the arguments."""
    a = build_parser().parse_args(argv)
    prices = C.load_prices(a.prices)
    tracker = C.make_tracker(a.max_usd, a.out, a.calls_log)
    meta = {"concurrency": a.concurrency, "model": a.model}
    inner = inner_chat or C.make_inner_chat(a.base_url, a.model, a.api_key_env, a.request_extra)
    sink = C.calls_sink(a.calls_log)
    its = items if items is not None else C.load_items(a)
    stats = C.run_groups(C.group_items(its), a.out, lambda g: process_group(
        g, mode=a.mode, no_write_model=a.no_write_model, embedder=embedder, tracker=tracker, meta=meta,
        make_chat=lambda: C.LoggedChat(inner, tracker, prices["library"], "library", sink)), tracker, a.concurrency, meta)
    return stats


if __name__ == "__main__":
    print(main())
