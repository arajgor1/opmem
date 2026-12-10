"""Write-time processing of the fast designs (docs/FAST_DESIGNS.md, "Write time").

One model call per session (per part, for a session longer than ~6,000 tokens counted as chars/4) returns a name
skeleton and 3-5 one-line notes, each citing the session's rounds by LOCAL number (r1..rk). A record is keyed by
`session_key(date, round_texts)`, so a session shared by many LongMemEval histories is processed once and mapped to
each item's global round ids at index time (opmem.itemview). Write time is untimed, so a reply that cannot be parsed is
salvaged member by member and, if nothing is left, asked again once.
"""
from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

from .core.text import alias_keys, lexical_entities
from .llm import ChatModel, parse_json

WRITE_PROMPT_VERSION = "write-v2"
WRITE_MAX_TOKENS = 1536
WRITE_MAX_SESSION_TOKENS = 6000      # chars/4; a longer session is cut at round boundaries
MAX_NOTES_PER_PART = 5
MAX_NOTE_CHARS = 300
REASK = "\n\nReply with one valid JSON object only."

WRITE_SYSTEM = """You index one chat session between a user and an AI assistant, so that questions about the user's life asked months later can be answered from the index. You see the session date and its rounds, numbered r1, r2, ... (a round is one user message and the assistant's reply).
1. "notes": write 3 to 5 notes (fewer if the session is trivial). Each note is one line: a fact, event, preference, plan or change about the user, with its date if known (use the session date to resolve words like "yesterday" or "last week"), and the numbers of the rounds that support it.
2. "skeleton": list at most 25 names worth indexing, the most specific ones: people, places, organisations, products, dates, numbers and events that the session mentions. Copy each name exactly as written. For each name give the numbers of the rounds that mention it.
Reply with one JSON object and nothing else, written compactly on a single line, with "notes" first and "skeleton" second:
{"notes": [{"text": "<one line>", "rounds": [2]}], "skeleton": [{"name": "<person, place, thing, date or number, copied exactly>", "rounds": [1, 3]}]}"""


def session_key(date: str, round_texts: list[str]) -> str:
    """Key of a session's write-time record: sha256 of json.dumps([date, round_texts], ensure_ascii=False)."""
    return hashlib.sha256(json.dumps([date, list(round_texts)], ensure_ascii=False).encode("utf-8")).hexdigest()


def split_session(round_texts: list[str], max_tokens: int = WRITE_MAX_SESSION_TOKENS) -> list[list[str]]:
    """Cut a session at round boundaries into parts of at most `max_tokens` (chars/4); a single round longer than
    that is a part of its own. A session that fits is one part; an empty session is no part."""
    parts: list[list[str]] = []
    cur: list[str] = []
    used = 0
    for t in round_texts:
        n = len(t) / 4
        if cur and used + n > max_tokens:
            parts.append(cur)
            cur, used = [], 0
        cur.append(t)
        used += n
    if cur:
        parts.append(cur)
    return parts


_SPEAKER = re.compile(r"^(?:User|Assistant):[ \t]*", re.M)


def strip_speakers(text: str) -> str:
    """Remove the loader's speaker labels ("User: ", "Assistant: ") at line starts."""
    return _SPEAKER.sub("", text)


def lexical_skeleton(text: str) -> list[str]:
    """opm_core's lexical entities of a text (speaker labels removed) plus their alias keys, normalized and sorted."""
    keys = set(lexical_entities(strip_speakers(text)))
    for k in list(keys):
        keys |= alias_keys(k)
    return sorted(k for k in keys if k)


def _user(date: str, texts: list[str]) -> str:
    return f"Session date: {date}\n\n" + "\n\n".join(f"r{j}:\n{t}" for j, t in enumerate(texts, 1))


def salvage_lists(text: str, keys: tuple[str, ...] = ("skeleton", "notes")) -> dict[str, list]:
    """Complete elements of the top-level list members named in `keys` of a cut-off reply, read element by
    element with strict JSON parsing (the same idea as opmem.core.jsonparse.salvage_members, which only reads
    object-valued members). Stops at the first malformed or cut-off element."""
    s = text or ""
    dec = json.JSONDecoder()
    out: dict[str, list] = {}

    def ws(j: int) -> int:
        while j < len(s) and s[j] in " \t\r\n":
            j += 1
        return j

    i = s.find("{")
    if i < 0:
        return out
    i += 1
    while True:
        i = ws(i)
        if i >= len(s) or s[i] != '"':
            return out
        try:
            key, i = dec.raw_decode(s, i)
        except ValueError:
            return out
        i = ws(i)
        if i >= len(s) or s[i] != ":":
            return out
        i = ws(i + 1)
        if i < len(s) and s[i] == "[":
            items, i, closed = [], i + 1, False
            while True:
                i = ws(i)
                if i >= len(s):
                    break
                if s[i] == "]":
                    closed, i = True, i + 1
                    break
                try:
                    v, i = dec.raw_decode(s, i)
                except ValueError:
                    break
                items.append(v)
                i = ws(i)
                if i < len(s) and s[i] == ",":
                    i += 1
            if key in keys:
                out[key] = items
            if not closed:
                return out
        else:
            try:
                _, i = dec.raw_decode(s, i)
            except ValueError:
                return out
        i = ws(i)
        if i >= len(s) or s[i] != ",":
            return out
        i += 1


_ROUND = re.compile(r"\s*[rR]?\s*(\d+)\s*$")


def _rounds(v, k: int) -> list[int]:
    """Valid round numbers (1..k, deduplicated, sorted) of a `rounds` value: ints, numeric strings and "r<N>"/"R<N>",
    alone or in a list; anything else is dropped."""
    out: set[int] = set()
    for x in (v if isinstance(v, list) else [v]):
        if isinstance(x, bool):
            continue
        if isinstance(x, int):
            n = x
        elif isinstance(x, str) and (m := _ROUND.match(x)):
            n = int(m.group(1))
        else:
            continue
        if 1 <= n <= k:
            out.add(n)
    return sorted(out)


def _clean(obj: dict, k: int, offset: int, usage: dict) -> tuple[list[dict], list[dict]]:
    """Skeleton names and notes of one part with round numbers shifted by `offset` into the whole session."""
    names: dict[str, set[int]] = {}
    sk = obj.get("skeleton")
    for e in (sk if isinstance(sk, list) else []):
        if not isinstance(e, dict) or not isinstance(e.get("name"), str):
            continue
        name, rs = e["name"].strip(), _rounds(e.get("rounds"), k)
        if name and rs:                                     # a name with no valid round is dropped
            names.setdefault(name, set()).update(r + offset for r in rs)
        else:
            usage["names_dropped"] += 1
    notes: list[dict] = []
    nt = obj.get("notes")
    for e in (nt if isinstance(nt, list) else []):
        if len(notes) >= MAX_NOTES_PER_PART:
            break
        if not isinstance(e, dict) or not isinstance(e.get("text"), str):
            continue
        text = " ".join(e["text"].split())[:MAX_NOTE_CHARS]
        if text:                                            # invalid round numbers are dropped, the note is kept
            rs = _rounds(e.get("rounds"), k)
            usage["notes_without_rounds"] += not rs
            notes.append({"text": text, "rounds": [r + offset for r in rs]})
    return [{"name": n, "rounds": sorted(r)} for n, r in names.items()], notes


def _parse(text: str) -> dict | None:
    """The reply as an object with `skeleton` and/or `notes`; None if nothing can be read."""
    obj = parse_json(text)
    if obj is not None:
        return obj
    sal = salvage_lists(text)
    return sal if (sal.get("skeleton") or sal.get("notes")) else None


def write_session(chat: ChatModel, date: str, round_texts: list[str]) -> dict:
    """Write-time record of one session: {key, prompt_version, skeleton, notes, usage}. Round numbers are local,
    1-based over the whole session (parts are shifted)."""
    usage = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "parse_errors": 0, "reasked": 0, "truncated": 0,
             "names_dropped": 0, "notes_without_rounds": 0, "empty_record": 0}
    skeleton: dict[str, set[int]] = {}
    notes: list[dict] = []
    offset = 0
    for part in split_session(round_texts):
        user = _user(date, part)
        msgs = [{"role": "system", "content": WRITE_SYSTEM}, {"role": "user", "content": user}]
        r = chat.chat(msgs, WRITE_MAX_TOKENS, role="write")
        _count(usage, r)
        obj = _parse(r.text)
        if obj is None:
            usage["parse_errors"] += 1
            usage["reasked"] += 1
            r = chat.chat([msgs[0], {"role": "user", "content": user + REASK}], WRITE_MAX_TOKENS, role="write")
            _count(usage, r)
            obj = _parse(r.text)
            if obj is None:
                usage["parse_errors"] += 1
                usage["empty_record"] += 1
        names, ns = _clean(obj or {}, len(part), offset, usage)
        for e in names:
            skeleton.setdefault(e["name"], set()).update(e["rounds"])
        notes.extend(ns)
        offset += len(part)
    return {"key": session_key(date, round_texts), "prompt_version": WRITE_PROMPT_VERSION,
            "skeleton": [{"name": n, "rounds": sorted(r)} for n, r in skeleton.items()], "notes": notes,
            "usage": usage}


def _count(usage: dict, r) -> None:
    usage["calls"] += 1
    usage["tokens_in"] += r.tokens_in
    usage["tokens_out"] += r.tokens_out
    usage["truncated"] += r.finish_reason == "length"


def summarize_records(records: dict[str, dict]) -> dict:
    """Totals of the records' usage counters plus the share of empty records (both parses failed)."""
    tot = {k: sum(r["usage"].get(k, 0) for r in records.values())
           for k in ("calls", "tokens_in", "tokens_out", "parse_errors", "reasked", "truncated", "names_dropped",
                     "notes_without_rounds", "empty_record")}
    tot["n_records"] = len(records)
    tot["empty_records"] = sum(1 for r in records.values() if r["usage"].get("empty_record"))
    tot["empty_record_share"] = tot["empty_records"] / len(records) if records else 0.0
    return tot


def process_sessions(chat: ChatModel, sessions: list[tuple[str, list[str]]], max_concurrency: int = 32,
                     summary: dict | None = None) -> dict[str, dict]:
    """Write-time records for (date, round_texts) sessions, one per unique key, in a thread pool. Errors propagate.
    If `summary` is given it is filled with `summarize_records` of the result."""
    unique: dict[str, tuple[str, list[str]]] = {}
    for date, texts in sessions:
        unique.setdefault(session_key(date, texts), (date, texts))
    with ThreadPoolExecutor(max_workers=max(1, max_concurrency)) as ex:
        recs = list(ex.map(lambda dt: write_session(chat, dt[0], dt[1]), unique.values()))
    out = {r["key"]: r for r in recs}
    if summary is not None:
        summary.update(summarize_records(out))
    return out
