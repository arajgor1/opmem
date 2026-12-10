"""RAG baseline through the same driver: `opmem.deep.run_item(system="RAG")` on the loaded item with the same chat
wrapper and embedder, same row format."""
from __future__ import annotations

import argparse
import time
from typing import Any

from . import common as C


def process_group(group: list[dict], *, make_chat, embedder: Any, meta: dict | None = None) -> list[dict]:
    from opmem import deep
    from opmem.index import ItemIndex
    chat = make_chat()
    ix = ItemIndex.from_item(group[0], embedder)         # the history is the same for every question of a group
    hist = C.history_tokens(group[0])
    write = {"sessions": len(C.sessions_of(group[0])), "calls": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0,
             "seconds": 0.0, "per_session": [], "failed_sessions": 0, "errors": {}, "notes": 0, "storage_bytes": None,
             "history_tokens": hist, "storage_bytes_per_1k_tokens": None, "rounds_exact": True}
    rows = []
    for k, item in enumerate(group):
        m, t0 = chat.mark(), time.perf_counter()
        res = deep.run_item(chat, "RAG", item, ix)
        row = C.row_base(item, "RAG", "rag", res["prediction"], time.perf_counter() - t0, chat.since(m), meta)
        row["write"] = write if k == 0 else None
        rows.append(row)
    return rows


def main(argv: list[str] | None = None, *, inner_chat: Any = None, embedder: Any = None,
         items: list[dict] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    C.add_common_args(p)
    a = p.parse_args(argv)
    prices = C.load_prices(a.prices)
    tracker = C.make_tracker(a.max_usd, a.out, a.calls_log)
    meta = {"concurrency": a.concurrency, "model": a.model}
    inner = inner_chat or C.make_inner_chat(a.base_url, a.model, a.api_key_env, a.request_extra)
    if embedder is None:
        from opmem.embed import FastEmbedder
        embedder = FastEmbedder(cache=False)
    sink = C.calls_sink(a.calls_log)
    its = items if items is not None else C.load_items(a)
    return C.run_groups(C.group_items(its), a.out, lambda g: process_group(
        g, embedder=embedder, meta=meta, make_chat=lambda: C.LoggedChat(inner, tracker, prices["library"], "library", sink)),
        tracker, a.concurrency, meta)


if __name__ == "__main__":
    print(main())
