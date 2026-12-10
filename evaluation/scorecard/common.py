"""Shared pieces of the scorecard drivers: arguments, the logging chat wrapper, the spend tracker, JSONL, resuming.

The wrapper records role, interval, tokens and the cached flag of every model call; it never sees or stores message
text, headers or keys.

Spend cap. Before every call the wrapper reserves a worst case (message characters / 3 as input tokens at the input
price plus max_tokens at the output price) and refuses the call when spent + outstanding reservations + this
reservation would exceed `--max-usd`. A call's cost is the endpoint's reported cost when the result carries one
("reported"), else list price x tokens ("list"); a call that raises is charged its reservation ("reserved"). Every
call is appended to the required calls log (a `pending` record with its reservation before the call, a `done` record
after it), and a run starts with spent = max(sum of the --out rows' usd + write usd, sum of the calls log), so the cap
holds across resumes and across a kill mid-call. The cap is per calls log; the operator tracks the account total. At
concurrency 1 the cap cannot be overshot by more than the estimate's error on one call (the reservation is a worst
case); at concurrency N up to N reservations are outstanding at once.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

BENCH_ALIASES = {"lme": "longmemeval", "longmemeval": "longmemeval", "locomo": "locomo"}


RETRY_BACKOFF_S = (2, 4, 8, 16, 30)       # seconds before retry 1, 2, ...; the last value repeats
sleep = time.sleep                         # module-level so tests can patch it


def rate_retries() -> int:
    """SC_RATE_RETRIES: how often a RateLimitError is retried (default 0 = never). Invalid values raise DriverError."""
    raw = os.environ.get("SC_RATE_RETRIES", "0").strip() or "0"
    try:
        n = int(raw)
    except ValueError:
        n = -1
    if n < 0:
        raise DriverError(f"SC_RATE_RETRIES must be an integer >= 0, got {raw!r}")
    return n


class SpendCapReached(RuntimeError):
    """A call would take the driver's logged spend past --max-usd; nothing further is called."""


class DriverError(RuntimeError):
    """A condition that must stop the whole run (not one item)."""


@dataclass(frozen=True)
class Price:
    in_per_mtok: float = 0.0
    out_per_mtok: float = 0.0

    def usd(self, tokens_in: float, tokens_out: float) -> float:
        return (tokens_in * self.in_per_mtok + tokens_out * self.out_per_mtok) / 1e6


def load_prices(path: str | Path) -> dict[str, Price]:
    """Prices JSON: {"input_per_mtok": x, "output_per_mtok": y} for both models, or per label
    {"library": {...}, "host": {...}}."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))

    def one(x: dict) -> Price:
        return Price(float(x["input_per_mtok"]), float(x["output_per_mtok"]))
    if "input_per_mtok" in d:
        return {"library": one(d), "host": one(d)}
    return {k: one(v) for k, v in d.items()}


def rows_spent(path: str | Path) -> float:
    """Spend recorded in a rows file: every row's usd plus its write record's usd."""
    return sum((r.get("usd") or 0.0) + ((r.get("write") or {}).get("usd") or 0.0) for r in read_jsonl(path))


def calls_spent(path: str | Path | None) -> float:
    """Spend in a calls log: per call id the last record's usd (a `pending` record counts its reservation)."""
    last: dict[str, float] = {}
    for r in read_jsonl(path) if path else []:
        last[r["call_id"]] = r["usd"]
    return sum(last.values())


class SpendTracker:
    """Thread-safe spend with a hard cap and reservations. `initial` is spend already made by earlier runs."""

    def __init__(self, max_usd: float | None, initial: float = 0.0) -> None:
        self.max_usd, self.spent, self.reserved, self._lock = max_usd, initial, 0.0, threading.Lock()
        self.initial, self.refused = initial, False       # refused: some call was turned away by the cap

    @property
    def capped(self) -> bool:
        return self.max_usd is not None and self.spent >= self.max_usd

    def reserve(self, usd: float) -> None:
        with self._lock:
            if self.max_usd is not None and self.spent + self.reserved + usd > self.max_usd:
                self.refused = True
                raise SpendCapReached(f"spent {self.spent:.4f} + reserved {self.reserved:.4f} + this call's worst "
                                      f"case {usd:.4f} USD would pass the cap of {self.max_usd} USD")
            self.reserved += usd

    def settle(self, reserved_usd: float, actual_usd: float) -> None:
        with self._lock:
            self.reserved -= reserved_usd
            self.spent += actual_usd

    def check(self) -> None:
        if self.capped:
            raise SpendCapReached(f"logged spend {self.spent:.4f} USD reached the cap of {self.max_usd} USD")


def make_tracker(max_usd: float, out: str | Path, calls_log: str | Path) -> SpendTracker:
    rate_retries()                                  # fail at startup on an invalid SC_RATE_RETRIES
    return SpendTracker(max_usd, max(rows_spent(out), calls_spent(calls_log)))


class LoggedChat:
    """Wraps a chat model; reserves, records and logs every call without its text. `calls` holds one dict per call."""

    def __init__(self, inner: Any, tracker: SpendTracker, price: Price, label: str = "library",
                 sink: Callable[[dict], None] | None = None) -> None:
        self.inner, self.tracker, self.price, self.label, self.sink = inner, tracker, price, label, sink
        self.calls: list[dict] = []

    def reservation(self, messages: list[dict], max_tokens: int) -> float:
        chars = sum(len(str(m.get("content", ""))) for m in messages)
        return self.price.usd(chars / 3, max_tokens)

    def chat(self, messages: list[dict], max_tokens: int, *, role: str = ""):
        """One logged call. With SC_RATE_RETRIES=N a RateLimitError is retried up to N times; every attempt is reserved
        against the cap, logged (retried attempts carry `retry`: k) and charged like any failed call."""
        retries = rate_retries()
        for k in range(retries + 1):
            try:
                return self._attempt(messages, max_tokens, role, k)
            except Exception as e:
                if type(e).__name__ != "RateLimitError" or k >= retries:
                    raise
                sleep(RETRY_BACKOFF_S[min(k, len(RETRY_BACKOFF_S) - 1)])

    def _attempt(self, messages: list[dict], max_tokens: int, role: str, k: int):
        res = self.reservation(messages, max_tokens)
        self.tracker.reserve(res)
        cid = uuid.uuid4().hex
        self._emit({"call_id": cid, "state": "pending", "label": self.label, "role": role, "usd": res,
                    "usd_source": "reserved", **({"retry": k} if k else {})})
        t0 = time.perf_counter()
        try:
            r = self.inner.chat(messages, max_tokens, role=role)
        except Exception as e:
            self.tracker.settle(res, res)
            self._done(cid, role, t0, time.perf_counter(), 0, 0, False, res, "reserved", type(e).__name__, k)
            raise
        reported = getattr(r, "cost", None)             # the endpoint's own cost (OpenRouter usage.cost), if exposed
        if r.cached:
            usd, src = 0.0, "cached"
        elif reported is not None:
            usd, src = float(reported), "reported"
        else:
            usd, src = self.price.usd(r.tokens_in, r.tokens_out), "list"
        self.tracker.settle(res, usd)
        self._done(cid, role, r.t_start, r.t_end, r.tokens_in, r.tokens_out, bool(r.cached), usd, src, None, k)
        return r

    def _emit(self, rec: dict) -> None:
        if self.sink:
            self.sink(rec)

    def _done(self, cid, role, t0, t1, tin, tout, cached, usd, src, error, retry: int = 0) -> None:
        rec = {"call_id": cid, "state": "done", "label": self.label, "role": role, "t_start": t0, "t_end": t1,
               "tokens_in": tin, "tokens_out": tout, "cached": cached, "usd": usd, "usd_source": src, "error": error,
               **({"retry": retry} if retry else {})}
        self.calls.append(rec)
        self._emit(rec)

    def mark(self) -> int:
        return len(self.calls)

    def since(self, mark: int) -> dict:
        cs = self.calls[mark:]
        srcs = {c["usd_source"] for c in cs if c["usd_source"] != "cached"}
        return {"n_calls": len(cs), "tokens_in": sum(c["tokens_in"] for c in cs),
                "tokens_out": sum(c["tokens_out"] for c in cs), "usd": sum(c["usd"] for c in cs),
                "usd_source": ("none" if not srcs else srcs.pop() if len(srcs) == 1 else "mixed"),
                "calls": [{k: c[k] for k in ("role", "tokens_in", "tokens_out", "usd", "usd_source", "cached")}
                          for c in cs]}


# ------------------------------------------------------------------ configuration
def add_common_args(p: argparse.ArgumentParser, host: bool = False) -> None:
    p.add_argument("--bench", choices=["lme", "locomo"], default="lme")
    p.add_argument("--data", help="raw benchmark file you downloaded (longmemeval_s_cleaned.json or locomo10.json); required")
    p.add_argument("--ids-file", help="item ids to run: JSON list, or one id per line (LongMemEval)")
    p.add_argument("--convs", help="comma-separated LoCoMo conversation ids (sample_id) to run")
    p.add_argument("--limit", type=int, help="run at most this many items (after filtering)")
    p.add_argument("--concurrency", type=int, default=1, help="items in parallel; latency subsets must use 1")
    p.add_argument("--out", required=True, help="JSONL rows file; items already in it are skipped (resume)")
    p.add_argument("--calls-log", required=True,
                   help="append-only JSONL of every call's cost (no message text); the cap is per calls log")
    p.add_argument("--prices", required=True, help="prices JSON: input_per_mtok / output_per_mtok (or per label)")
    p.add_argument("--max-usd", type=float, required=True, help="hard cap on this calls log's spend (reservations)")
    p.add_argument("--base-url", default=os.environ.get("OPMEM_BASE_URL"), help="default: $OPMEM_BASE_URL")
    p.add_argument("--model", default=os.environ.get("OPMEM_MODEL"), help="default: $OPMEM_MODEL")
    p.add_argument("--api-key-env", help="NAME of the environment variable that holds the key (never the key)")
    p.add_argument("--request-extra", help="JSON file of extra request body settings (provider pin, reasoning, usage)")
    if host:
        p.add_argument("--host-base-url", default=os.environ.get("OPMEM_HOST_BASE_URL"))
        p.add_argument("--host-model", default=os.environ.get("OPMEM_HOST_MODEL"))
        p.add_argument("--host-api-key-env")
        p.add_argument("--host-request-extra")


def make_inner_chat(base_url: str | None, model: str | None, api_key_env: str | None, request_extra: str | None,
                    http_client: Any = None) -> Any:
    """The opmem OpenAI-compatible client with no SDK retries (every attempt is a logged, reserved call)."""
    from opmem.llm import OpenAIChat
    if not base_url or not model:
        raise DriverError("set the endpoint and model (OPMEM_BASE_URL / OPMEM_MODEL or --base-url / --model)")
    if api_key_env and not os.environ.get(api_key_env):
        raise DriverError(f"the environment variable named {api_key_env!r} is not set")
    extra = json.loads(Path(request_extra).read_text(encoding="utf-8")) if request_extra else None
    return OpenAIChat(base_url, model, api_key_env, max_retries=0, http_client=http_client, extra_body=extra or None)


# ------------------------------------------------------------------ items
def read_ids(path: str | Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8").strip()
    try:
        whole = json.loads(text)
    except json.JSONDecodeError:
        whole = None
    if isinstance(whole, dict) and "ids" in whole:                # one JSON object with an "ids" list
        return [str(i) for i in whole["ids"]]
    if isinstance(whole, list):
        return [x["item_id"] if isinstance(x, dict) else str(x) for x in whole]
    return [json.loads(ln)["item_id"] if ln.startswith("{") else ln.strip() for ln in text.splitlines() if ln.strip()]


def select_items(items: list[dict], ids: Iterable[str] | None = None, convs: Iterable[str] | None = None,
                 limit: int | None = None) -> list[dict]:
    """Filter by id and/or LoCoMo conversation, keeping order (ids order if given), then cut to `limit`."""
    if ids is not None:
        by = {it["item_id"]: it for it in items}
        missing = [i for i in ids if i not in by]
        if missing:
            raise DriverError(f"{len(missing)} ids are not in the data file, first: {missing[0]}")
        items = [by[i] for i in ids]
    if convs:
        cs = set(convs)
        items = [it for it in items if it.get("conv_id") in cs]
    return items[:limit] if limit else items


def load_items(args: argparse.Namespace) -> list[dict]:
    from . import lme_data
    bench = BENCH_ALIASES[args.bench]
    path = args.data
    if not path:
        raise DriverError("pass --data: the path of longmemeval_s_cleaned.json or locomo10.json (see evaluation/data/README.md)")
    items = lme_data.load_longmemeval(path) if bench == "longmemeval" else lme_data.load_locomo(path)
    return select_items(items, read_ids(args.ids_file) if args.ids_file else None,
                        args.convs.split(",") if args.convs else None, args.limit)


def group_items(items: list[dict]) -> list[list[dict]]:
    """LongMemEval: one group per question. LoCoMo: one group per conversation (history written once)."""
    groups: dict[str, list[dict]] = {}
    for it in items:
        key = it.get("conv_id") if it["bench"] == "locomo" else it["item_id"]
        groups.setdefault(key, []).append(it)
    return list(groups.values())


def sessions_of(item: dict) -> list[tuple[str, str, list[dict]]]:
    """[(session id, date, origins)] in chronological order."""
    out: dict[str, tuple[str, list[dict]]] = {}
    for o in item["origins"]:
        out.setdefault(o["sid"], (o["date"], []))[1].append(o)
    return [(sid, d, os_) for sid, (d, os_) in out.items()]


def history_tokens(item: dict) -> float:
    """History size as chars/4."""
    return sum(len(o["text"]) for o in item["origins"]) / 4


def parse_session_date(s: str) -> datetime:
    """A benchmark session date as a naive (UTC) datetime: 'YYYY/MM/DD (Ddd) HH:MM' or 'H:MM pm on D Month, YYYY'."""
    m = re.match(r"\s*(\d{4})/(\d{2})/(\d{2})(?:\s*\(\w+\))?\s*(\d{1,2}):(\d{2})", s)
    if m:
        y, mo, d, h, mi = map(int, m.groups())
        return datetime(y, mo, d, h, mi)
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %B %Y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            pass
    raise ValueError(f"unrecognised session date {s!r}")


def origin_messages(bench: str, text: str) -> list[dict]:
    """Messages that `opmem.memory.messages_to_rounds` turns back into exactly this origin text as one round."""
    if bench == "locomo":                       # 'Speaker: line' blocks: a non-user role keeps each block one round
        head, _, rest = text.partition(": ")
        return [{"role": head, "content": rest}]
    if text.startswith("User: "):
        body = text[len("User: "):]
        i = body.find("\nAssistant: ")
        if i >= 0:
            return [{"role": "user", "content": body[:i]}, {"role": "assistant", "content": body[i + 12:]}]
        return [{"role": "user", "content": body}]
    if text.startswith("Assistant: "):
        return [{"role": "assistant", "content": text[len("Assistant: "):]}]
    return [{"role": "user", "content": text}]


def session_messages(bench: str, origins: list[dict]) -> tuple[list[dict], bool]:
    """All messages of a session and whether they regroup into exactly the loader's rounds."""
    from opmem.memory import messages_to_rounds
    msgs = [m for o in origins for m in origin_messages(bench, o["text"])]
    return msgs, messages_to_rounds(msgs) == [o["text"] for o in origins]


# ------------------------------------------------------------------ rows
def row_base(item: dict, design: str, config: str, prediction: str, latency_s: float, usage: dict,
             meta: dict | None = None) -> dict:
    """A result row. `meta` ({concurrency, model}) is recorded on every row."""
    return {**(meta or {}), "conv_id": item.get("conv_id"), "bench": item["bench"], "item_id": item["item_id"], "qtype": item["qtype"],
            "abstention": bool(item["abstention"]), "question": item["question"], "gold": item["answer"],
            "prediction": prediction, "latency_s": latency_s, "n_calls": usage["n_calls"],
            "tokens_in": usage["tokens_in"], "tokens_out": usage["tokens_out"], "usd": usage["usd"],
            "usd_source": usage["usd_source"], "calls": usage["calls"], "design": design, "config": config}


def error_row(item: dict, reason: str, meta: dict | None = None, **extra: Any) -> dict:
    """A row that counts as wrong in the summary: status 'error', with the reason (an exception class name,
    'write_failed' or 'mode_fallback')."""
    return {**(meta or {}), "conv_id": item.get("conv_id"), "bench": item["bench"], "item_id": item["item_id"],
            "qtype": item["qtype"], "abstention": bool(item["abstention"]), "question": item["question"],
            "gold": item["answer"], "prediction": "", "status": "error", "error": reason, "reason": reason, **extra}


def append_jsonl(path: str | Path, rows: list[dict], lock: threading.Lock | None = None) -> None:
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with (lock or threading.Lock()):
        with open(path, "a", encoding="utf-8") as f:
            f.write(blob)


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def done_ids(path: str | Path) -> set[str]:
    """Ids with a finished (error-free) row in the output file."""
    return {r["item_id"] for r in read_jsonl(path) if not r.get("error")}


def run_groups(groups: list[list[dict]], out: str | Path, work: Callable[[list[dict]], list[dict]],
               tracker: SpendTracker, concurrency: int = 1, meta: dict | None = None) -> dict:
    """Run `work(group)` for every group not fully done, appending rows as each group finishes. A non-fatal exception
    becomes an error row per item of the group (retried on the next run). SpendCapReached and DriverError stop the run
    after the groups in flight; the summary says whether the cap stopped it."""
    done = done_ids(out)
    todo = [g for g in groups if not all(it["item_id"] in done for it in g)]
    lock, stop = threading.Lock(), threading.Event()
    stats = {"groups_total": len(groups), "groups_skipped": len(groups) - len(todo), "groups_run": 0,
             "stopped_by_cap": False, "errors": 0}
    fatal: list[BaseException] = []

    def one(g: list[dict]) -> None:
        if stop.is_set():
            return
        try:
            rows = work([it for it in g if it["item_id"] not in done] or g)
        except SpendCapReached:
            stats["stopped_by_cap"] = True
            stop.set()
            return
        except DriverError as e:
            fatal.append(e)
            stop.set()
            return
        except Exception as e:
            stats["errors"] += 1
            rows = [error_row(it, type(e).__name__, meta) for it in g]
        append_jsonl(out, rows, lock)
        stats["groups_run"] += 1

    if concurrency <= 1:
        for g in todo:
            one(g)
    else:
        with ThreadPoolExecutor(concurrency) as ex:
            list(ex.map(one, todo))
    if fatal:
        raise fatal[0]
    stats["spent_usd"], stats["spent_at_start_usd"] = tracker.spent, tracker.initial
    return stats


def calls_sink(path: str | None, lock: threading.Lock | None = None) -> Callable[[dict], None] | None:
    if not path:
        return None
    lk = lock or threading.Lock()
    return lambda rec: append_jsonl(path, [rec], lk)
