"""`Memory`: the public API of the library (the library's public contract).

Everything model-facing goes through the same code path as the speed-test research harness: a user's stored sessions become a
pilot-format item (rounds as origins, oldest session first), `opmem.itemview.ItemView` indexes it (model mode when
every session has notes and a name skeleton written by the current write-time prompt, lexical mode otherwise) and
`opmem.fast` / `opmem.deep` run on it with a `Trace`.

Behaviour worth knowing
- `add` returns round ids at once. Embeddings, notes and skeleton are produced by a background worker; `search` and
  `ask` never wait for it: rounds without a stored embedding are embedded on the query path, and a user with any
  unprocessed session is served by the lexical view (FAST-B-lex) until `flush()` has finished.
- A session keeps the date of its first `add`; rounds appended later join it and inherit that date.
- `search(mode="fast")` is the FAST-B retrieval path (seeds, skeleton expansion, rank) without the answer call, cut to
  `limit`. Its `score` is the hybrid retrieval score in [0, 1]; the order is the design's rank, which also credits
  shared entities, so scores need not be monotone.
- Failed write-time sessions are retried when the Memory is opened with a model (at most `store.MAX_ATTEMPTS` times in
  all) and on `retry_failed()`; `stats()` reports failures by error class. If `api_key_env` names a variable that is
  unset at construction, a warning is issued, `stats()["warnings"]` says so, sessions are stored lexically (no model
  call is attempted, so no attempts are burned) and are written with the model the next time the Memory is opened with
  the variable set; `ask()` raises MissingApiKeyError until then.
- `ask(mode="fast")` runs the selected design (defaults.FAST_DESIGN with FAST_CONFIG: v2 answer prompt, empty-answer
  fix, question-ranked notes) on a model view and FAST-B-lex with defaults.FAST_B_CONFIG on a lexical view;
  `ask(mode="fast-max")` is the same with FAST_MAX_CONFIG (the sessions' notes plus the best ranked ones, costlier);
  `search(mode="fast")` always uses FAST_B_CONFIG. The result names the design and the configuration label that ran.
- Host-written notes: `add(..., notes=[...], names=[...])` stores notes (and names to index) that the caller, typically
  the host model of an MCP client, wrote itself. The session's write-time record is then the host's (`host-v1`): no
  model call is ever made for it, its notes are embedded and searchable at once (`search_notes`, `ask`), and the worker
  only embeds its rounds. A store whose sessions all have a write-time record (model-written, host-written, or, once
  one session is host-written, none because it was stored without notes or a model) is served by the model view.
  Deleting one round of such a session keeps its notes (the library cannot rewrite what the host wrote); forgetting
  the session or the user deletes them.
- The API key is read from the named environment variable at call time; it is never stored, logged or written.
"""
from __future__ import annotations

import atexit
import os
import uuid
import warnings
import weakref
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Mapping

import numpy as np

from . import deep, fast
from .defaults import DEFAULT_PATH, DEFAULT_USER, FAST_B_CONFIG, FAST_CONFIG, FAST_DESIGN, FAST_MAX_CONFIG
from .embed import Embedder, FastEmbedder, text_key
from .fast import FastConfig
from .index import ItemIndex
from .itemview import ItemView
from .llm import ChatModel, OpenAIChat
from .store import HOST_PROMPT_VERSION, Store, embedder_name, lme_date, utc_iso
from .trace import Trace
from .worker import Worker, embed_missing
from .writetime import MAX_NOTE_CHARS, WRITE_PROMPT_VERSION, session_key

NO_MEMORY_ANSWER = "I have no stored memories for this user."
MAX_HOST_NOTES = 8
MAX_HOST_NAMES = 25
ASK_MODES = ("fast", "fast-max", "deep")


class OpmemError(Exception):
    """Base class of the library's errors."""


class ModelRequiredError(OpmemError):
    """`ask()` was called on a Memory built without a model."""


class MissingApiKeyError(OpmemError):
    """The environment variable named by `api_key_env` is not set."""


class _EndpointChat:
    """OpenAIChat that checks its key variable first, so a missing variable is named instead of raising KeyError."""

    def __init__(self, inner: ChatModel, api_key_env: str | None) -> None:
        self._inner, self._env = inner, api_key_env

    def chat(self, messages: list[dict], max_tokens: int, *, role: str = ""):
        if self._env and not os.environ.get(self._env):
            raise MissingApiKeyError("the environment variable named by api_key_env is not set; "
                                     "the model endpoint needs the key it holds")
        return self._inner.chat(messages, max_tokens, role=role)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def messages_to_rounds(messages_or_text: Any) -> list[str]:
    """Rounds of what `add` receives. A string is one round (verbatim). A list of {role, content} messages is grouped as
    the research harness does: a user message plus the assistant reply right after it is one round, any other message
    its own; round text is 'Role: content' lines joined by newlines, blank contents included (a round is never dropped).
    A blank plain string is not stored."""
    if isinstance(messages_or_text, str):
        return [messages_or_text] if messages_or_text.strip() else []
    msgs = [messages_or_text] if isinstance(messages_or_text, dict) else messages_or_text
    if not isinstance(msgs, (list, tuple)):
        raise TypeError("add() takes a string or a list of {'role', 'content'} messages")
    for m in msgs:
        if not (isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)):
            raise TypeError("every message must be a dict with string 'role' and 'content'")
    out, i = [], 0
    while i < len(msgs):
        block = [msgs[i]]
        if msgs[i]["role"] == "user" and i + 1 < len(msgs) and msgs[i + 1]["role"] == "assistant":
            block.append(msgs[i + 1])
        i += len(block)
        out.append("\n".join(f"{t['role'].capitalize()}: {t['content'].strip()}" for t in block))
    return out


def _one_line_list(values: Any, what: str, limit: int) -> list[str]:
    """`values` as at most `limit` one-line strings cut to MAX_NOTE_CHARS, empties and exact repeats dropped."""
    if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"{what} must be a list of strings")
    if len(values) > limit:
        raise ValueError(f"at most {limit} {what} per call, got {len(values)}")
    lines = (" ".join(v.split())[:MAX_NOTE_CHARS] for v in values)
    return list(dict.fromkeys(line for line in lines if line))


def clean_host_notes(notes: Any, names: Any) -> tuple[list[str], list[str]]:
    """Validate and normalise host-written notes and names (ValueError on a bad argument): lists of strings, at most
    8 notes and 25 names, each collapsed to one line and cut to 300 characters; empty ones and exact repeats dropped.
    None counts as an empty list."""
    return (_one_line_list([] if notes is None else notes, "notes", MAX_HOST_NOTES),
            _one_line_list([] if names is None else names, "names", MAX_HOST_NAMES))


def _uid(user_id: Any) -> str:
    """A user id must be a non-empty string."""
    if not isinstance(user_id, str):
        raise TypeError(f"user_id must be a string, got {type(user_id).__name__}")
    if not user_id.strip():
        raise ValueError("user_id must not be empty")
    return user_id


@dataclass
class _Corpus:
    """A user's stored history as the research harness's item plus what is needed to map results back."""
    item: dict
    rounds: list[dict]                       # by oid: {id, session_id, timestamp, text}
    records: dict[str, dict] | None          # write-time records by session key; None -> lexical view
    labels: dict[str, dict]                  # item session label (S1, S2, ...) -> {session_id, timestamp}
    note_source: dict[tuple[str, str], str]  # (session id, note text) -> 'model' | 'host'


class Memory:
    """Long-term memory in one SQLite file. See the module docstring.

    `user_id` defaults to "default" on add, search, ask, forget (with a session or memory id), and export; `stats()`
    without a user covers the whole file.

    `model` is a model name for an OpenAI-compatible endpoint (`base_url`, optional `api_key_env` naming the variable
    that holds the key) or, for tests and embedding applications, any object with `chat(messages, max_tokens, *, role)`.
    `request_extra` (advanced, default None) is a dict sent as the endpoint request's `extra_body` (a provider routing
    or reasoning setting); it may not contain credentials or headers, and it applies only when `model` is a name.
    """

    def __init__(self, path: str = DEFAULT_PATH, model: str | ChatModel | None = None, base_url: str | None = None,
                 api_key_env: str | None = None, embedder: Embedder | None = None,
                 fast_config: FastConfig | None = None, request_extra: dict | None = None) -> None:
        self._closed = True
        if isinstance(model, str) and not base_url:
            raise ValueError("model=<name> needs base_url=<OpenAI-compatible endpoint>; opmem never falls back to a "
                             "default or environment-provided endpoint")
        self.store = Store(path)
        self._worker: Worker | None = None
        try:
            self.embedder: Embedder = embedder if embedder is not None else FastEmbedder(cache=False)
            self.fast_config = fast_config or FAST_CONFIG
            self.fast_max_config = (replace(fast_config, notes_mode="sessions+ranked", notes_k=20) if fast_config
                                    else FAST_MAX_CONFIG)
            self.fast_b_config = FAST_B_CONFIG
            self._api_key_env = api_key_env if isinstance(model, str) else None
            self._notes_disabled = False
            if model is None:
                self.chat: ChatModel | None = None
            elif isinstance(model, str):
                self.chat = _EndpointChat(OpenAIChat(base_url, model, api_key_env, extra_body=request_extra),
                                       api_key_env)
            else:
                self.chat = model
            worker_chat = self.chat
            if self._api_key_env and not os.environ.get(self._api_key_env):
                warnings.warn("the environment variable named by api_key_env is not set: sessions are stored without "
                              "model-written notes and ask() will fail until it is set; reopen the Memory after "
                              "setting it", UserWarning, stacklevel=2)
                worker_chat = None
                self._notes_disabled = True
            self._closed = False
            self._worker = Worker(self.store, self.embedder, worker_chat)
            for user_id, session_id in self.store.sessions_to_process(worker_chat is not None):
                self._worker.submit(user_id, session_id)
        except BaseException:
            self._closed = True
            if self._worker is not None:
                self._worker.close(wait=False)
            self.store.close()
            raise
        ref = weakref.ref(self)
        self._atexit = lambda: (m := ref()) and m._shutdown(wait=False)
        atexit.register(self._atexit)

    # ------------------------------------------------------------------ writing
    def add(self, messages_or_text: Any, user_id: str = DEFAULT_USER, session_id: str | None = None,
            timestamp: datetime | str | None = None, metadata: dict | None = None,
            notes: list[str] | None = None, names: list[str] | None = None) -> list[int]:
        """Store text or chat messages verbatim and return the new round ids at once; write-time processing runs in
        the background. `timestamp` (datetime or ISO string, UTC if naive) defaults to now; `session_id` to a new
        one.

        `notes` (at most 8 one-line strings of at most 300 characters; `[]` counts) and `names` (at most 25 specific
        names: people, places, products, dates, numbers) are the caller's own write-time record of this text. Given
        either, the session's record is host-written: the notes are embedded and stored in the same transaction as
        the rounds, each name is linked to the rounds of this call that mention it (all of them if none does), and the
        session counts as processed, so the background worker never calls the model for it. Adding again to such a
        session appends notes (an exact repeat is skipped) and keeps the earlier ones, with or without new notes.
        A longer note list, too many names, or a non-string is refused with ValueError, before anything is stored."""
        self._check_open()
        user_id = _uid(user_id)
        host = None
        if notes is not None or names is not None:
            clean_notes, clean_names = clean_host_notes(notes, names)
            vecs = self.embedder.embed_docs(clean_notes) if clean_notes else []
            host = {"notes": clean_notes, "names": clean_names, "model": embedder_name(self.embedder),
                    "embeddings": {text_key(t): np.asarray(v, np.float32) for t, v in zip(clean_notes, vecs)}}
        texts = messages_to_rounds(messages_or_text)
        if not texts:
            return []
        ts = utc_iso(timestamp if timestamp is not None else _utcnow())
        sid = session_id or uuid.uuid4().hex
        ids = self.store.add_rounds(user_id, sid, texts, ts, metadata or {}, host)
        self._worker.submit(user_id, sid)
        return ids

    def forget(self, user_id: str | None = None, session_id: str | None = None,
               memory_id: int | None = None) -> int:
        """Hard delete a round (`memory_id`), a session (`session_id`) or everything of the user; returns the number of
        rounds deleted. Rows, index entries, embeddings, notes and skeleton keys go, and the file is vacuumed. Remaining
        sessions that lost a round are re-processed (their notes may have quoted it). With no argument at all it raises
        ValueError; `forget(user_id="x")` deletes that user's memories; `session_id` / `memory_id` alone refer to the
        default user."""
        self._check_open()
        if user_id is None and session_id is None and memory_id is None:
            raise ValueError("say which user, session or memory to forget: forget(user_id=...), "
                             "forget(session_id=...) or forget(memory_id=...)")
        user_id = _uid(DEFAULT_USER if user_id is None else user_id)
        n, remaining = self.store.delete(user_id, session_id, memory_id)
        for sid in remaining:
            self._worker.submit(user_id, sid)
        return n

    def retry_failed(self, user_id: str | None = None) -> int:
        """Queue every failed write-time session (of one user or all) again with a fresh attempt count; returns
        how many."""
        self._check_open()
        rows = self.store.retry_failed(None if user_id is None else _uid(user_id))
        for u, sid in rows:
            self._worker.submit(u, sid)
        return len(rows)

    def import_embeddings(self, vectors: Mapping[str, Any]) -> int:
        """Load precomputed document vectors, keyed by `opmem.embed.text_key(text)` (sha1 of the UTF-8 text), under
        this Memory's embedder name; used to run the library on the research harness's stored vectors (parity runs). They
        replace stored vectors of the same text. Call it after `add()`: a vector whose text is not stored is ignored.
        Every vector must be 1-D with the embedder's dimension (or that of the vectors already stored); otherwise
        ValueError. Returns how many vectors were kept."""
        self._check_open()
        name = embedder_name(self.embedder)
        dims = {int(np.shape(v)[0]) if np.ndim(v) == 1 else -1 for v in vectors.values()}
        expected = getattr(self.embedder, "dim", None) or self.store.embedding_dim(name)
        if -1 in dims or len(dims) > 1 or (expected is not None and dims and dims != {expected}):
            raise ValueError(f"import_embeddings: vectors must be 1-D with dimension {expected or 'one common value'}, "
                             f"got dimensions {sorted(d for d in dims if d >= 0)}")
        return self.store.put_embeddings(name, dict(vectors), replace=True)

    def flush(self, timeout: float | None = None) -> bool:
        """Wait for background processing; False if `timeout` seconds passed first."""
        self._check_open()
        return self._worker.flush(timeout)

    def close(self) -> None:
        """Finish background processing and close the file. Safe to call twice."""
        self._shutdown(wait=True)

    def _shutdown(self, wait: bool) -> None:
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self._atexit)
        self._worker.close(wait)
        self.store.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("this Memory is closed")

    # ------------------------------------------------------------------ reading
    def export(self, user_id: str = DEFAULT_USER) -> dict:
        """Everything stored for the user (sessions, rounds, notes, skeleton names) as a JSON-serialisable dict."""
        self._check_open()
        return self.store.export_user(_uid(user_id))

    def stats(self, user_id: str | None = None) -> dict:
        """Counts of sessions (pending, processed, failed), failures by error class (`errors`), rounds and notes, and
        `warnings` (e.g. an unset api_key_env variable)."""
        self._check_open()
        out = self.store.stats(None if user_id is None else _uid(user_id))
        out["warnings"] = (["model notes disabled for this instance (the api_key_env variable was not set when it was "
                            "opened); set it and reopen the Memory"] if self._notes_disabled else [])
        return out

    def search(self, query: str, user_id: str = DEFAULT_USER, limit: int = 10, mode: str = "fast") -> list[dict]:
        """Exact stored quotes for a query, best first: [{quote, source_id, session_id, session (the same
        value, as in ask citations), timestamp, score}]. mode "fast"
        is the FAST-B retrieval path (hybrid seeds, skeleton expansion, rank; no model call); "keyword" is FTS5 BM25."""
        self._check_open()
        if mode not in ("fast", "keyword"):
            raise ValueError(f"search mode must be 'fast' or 'keyword', got {mode!r}")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        user_id = _uid(user_id)
        if mode == "keyword":
            hits = self.store.keyword_search(user_id, query, limit)
            by_id = {r["id"]: r for r in self.store.user_rounds(user_id)}
            return [self._hit(by_id[h["id"]], h["score"]) for h in hits if h["id"] in by_id]
        corpus = self._corpus(user_id, query)
        if not corpus.rounds:
            return []
        return self._search_fast(corpus, self._view(corpus, self.fast_b_config), query, limit)

    def _search_fast(self, corpus: _Corpus, view: ItemView, query: str, limit: int) -> list[dict]:
        cfg = self.fast_b_config
        ret = view.retrieve(query)
        seeds = view.seed_rounds(ret, cfg.n_candidates)
        qkeys = view.question_keys(query)
        order = view.rank(view.expand(qkeys, seeds, ret.round_scores, cfg.hop_limit), ret.round_scores, qkeys)
        if len(order) < limit:                          # fewer candidates than asked for: pad by retrieval rank
            have = set(order)
            order += [o for o in view.candidate_rounds(ret, limit + len(order)) if o not in have]
        return [self._hit(corpus.rounds[o], float(ret.round_scores[o])) for o in order[:limit]]

    def recall(self, query: str, user_id: str = DEFAULT_USER, limit: int = 10, notes_limit: int = 10,
               mode: str = "fast") -> dict:
        """`search(query, ...)` and `search_notes(query, ...)` in one call that builds the corpus and the view once:
        {"results": [...], "notes": [...]} (what the MCP `recall` tool returns). The notes are the same in both modes: the
        quotes come from `search(mode=...)`, the notes from `search_notes`."""
        self._check_open()
        if mode not in ("fast", "keyword"):
            raise ValueError(f"search mode must be 'fast' or 'keyword', got {mode!r}")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if notes_limit < 0:
            raise ValueError("limit must not be negative")
        user_id = _uid(user_id)
        if mode == "keyword":
            return {"results": self.search(query, user_id, limit, "keyword"),
                    "notes": self.search_notes(query, user_id, notes_limit)}
        corpus = self._corpus(user_id, query)
        if not corpus.rounds:
            return {"results": [], "notes": []}
        view = self._view(corpus, self.fast_b_config)
        notes = self._notes_of(corpus, view, query, notes_limit)
        return {"results": self._search_fast(corpus, view, query, limit), "notes": notes}

    def ask(self, question: str, user_id: str = DEFAULT_USER, mode: str = "fast",
            question_date: str | datetime | None = None) -> dict:
        """Answer from the stored history with the configured model: {answer, citations, mode, design, config}.
        `mode` is "fast", "fast-max" (fast with more notes; costlier) or "deep"; `design` the design that ran (FAST-B,
        FAST-B-lex when a session has no write-time record yet, or OPM-R) and `config` its label ("fast", "fast-max",
        "fast-lex", "deep"). Citations are
        the exact stored rounds the design used, [{quote, source_id, session, timestamp}]. `question_date` is the date
        the model is told the question is asked on (a string is used verbatim, e.g. 'YYYY/MM/DD (Ddd) HH:MM'; a datetime
        is formatted so); the default is now (UTC)."""
        self._check_open()
        user_id = _uid(user_id)
        if mode not in ASK_MODES:
            raise ValueError(f"ask mode must be one of {ASK_MODES}, got {mode!r}")
        if self.chat is None:
            raise ModelRequiredError("ask() needs a model: build the Memory with model=... (and base_url=..., "
                                     "api_key_env=... if the endpoint needs a key); search() works without one")
        corpus = self._corpus(user_id, question, question_date)
        if not corpus.rounds:
            return {"answer": NO_MEMORY_ANSWER, "citations": [], "mode": mode, "design": "none", "config": "none"}
        trace = Trace()
        if mode == "deep":
            ix = ItemIndex.from_item(corpus.item, self.embedder, self._round_vectors(corpus))
            res = deep.run_item(self.chat, "OPM-R", corpus.item, ix, trace)
            ids, design, pred = res["evidence_oids"], "OPM-R", res["prediction"]
            label = "deep"
        else:
            lex = corpus.records is None
            cfg = self.fast_b_config if lex else (self.fast_max_config if mode == "fast-max" else self.fast_config)
            view = self._view(corpus, cfg)
            design = "FAST-B-lex" if lex else FAST_DESIGN
            label = "fast-lex" if lex else mode
            runner = fast.run_fast_b_lex if lex else (fast.run_fast_a if FAST_DESIGN == "FAST-A" else fast.run_fast_b)
            res = runner(view, self.chat, trace, cfg)
            ids, pred = res["evidence_ids"], res["prediction"]
        cites = [{"quote": corpus.rounds[o]["text"], "source_id": corpus.rounds[o]["id"],
                  "session": corpus.rounds[o]["session_id"], "timestamp": corpus.rounds[o]["timestamp"]}
                 for o in sorted(ids)]
        return {"answer": pred, "citations": cites, "mode": mode, "design": design, "config": label}

    def search_notes(self, query: str, user_id: str = DEFAULT_USER, limit: int = 10) -> list[dict]:
        """The notes ranked highest for the query by the unit retrieval of the fast design (hybrid BM25 and embedding
        over rounds and notes; the ranking `ask(mode="fast")` uses for its notes), best first, from any session:
        [{text, session, timestamp, source ('model' | 'host')}]. No model call. Empty when no note exists or the
        history is still served lexically (a session without a write-time record yet)."""
        self._check_open()
        user_id = _uid(user_id)
        if limit < 0:
            raise ValueError("limit must not be negative")
        if limit == 0:
            return []
        corpus = self._corpus(user_id, query)
        if not corpus.rounds or corpus.records is None:
            return []
        return self._notes_of(corpus, self._view(corpus, replace(self.fast_b_config, notes=True)), query, limit)

    def _notes_of(self, corpus: _Corpus, view: ItemView, query: str, limit: int) -> list[dict]:
        """The `limit` best-ranked notes of a view (see `search_notes`); built with notes on, else rebuilt so."""
        if limit == 0 or corpus.records is None:
            return []
        if not view.notes_requested:
            view = self._view(corpus, replace(self.fast_b_config, notes=True))
        if not view.notes:
            return []
        n = view.n_rounds
        out = []
        for u in [u - n for u in view.retrieve(query).unit_order if u >= n][:limit]:
            note = view.notes[u]
            s = corpus.labels[note.sid]
            out.append({"text": note.text, "session": s["session_id"], "timestamp": s["timestamp"],
                        "source": corpus.note_source.get((s["session_id"], note.text), "model")})
        return out

    # ------------------------------------------------------------------ the corpus
    @staticmethod
    def _hit(r: dict, score: float) -> dict:
        return {"quote": r["text"], "source_id": r["id"], "session_id": r["session_id"], "session": r["session_id"],
                "timestamp": r["timestamp"], "score": score}

    def _corpus(self, user_id: str, question: str, question_date: str | datetime | None = None) -> _Corpus:
        """The user's history as a pilot-format item (oid = position, sid = chronological label S1, S2, ...) and, if
        every session has current write-time results, the records for a model view."""
        with self.store.tx():                                    # one snapshot: the worker cannot interleave
            sessions = self.store.user_sessions(user_id)
            all_rounds = self.store.user_rounds(user_id)
            notes = self.store.user_notes(user_id)
            skel = self.store.user_skeleton(user_id)
        by_session: dict[str, list[dict]] = {}
        for r in all_rounds:
            by_session.setdefault(r["session_id"], []).append(r)
        origins: list[dict] = []
        rounds: list[dict] = []
        records: dict[str, dict] | None = {}
        labels = {f"S{k + 1}": {"session_id": s["session_id"], "timestamp": s["timestamp"]}
                  for k, s in enumerate(sessions)}
        note_source = {(n["session_id"], n["text"]): n["source"] for n in notes}
        has_host = any(s["prompt_version"] == HOST_PROMPT_VERSION for s in sessions)
        for k, s in enumerate(sessions):
            rs = by_session.get(s["session_id"], [])
            date = lme_date(s["timestamp"])
            texts = [r["text"] for r in rs]
            for r in rs:
                origins.append({"oid": len(origins), "sid": f"S{k + 1}", "date": date, "text": r["text"]})
                rounds.append(r)
            key = session_key(date, texts)
            if records is not None and rs:
                bare = has_host and s["prompt_version"] is None          # stored without notes next to host-written ones
                if not (s["status"] == "processed" and s["writetime_key"] == key
                        and (s["prompt_version"] in (WRITE_PROMPT_VERSION, HOST_PROMPT_VERSION) or bare)):
                    records = None
                else:
                    local = {r["id"]: j + 1 for j, r in enumerate(rs)}
                    names: dict[str, set[int]] = {}
                    for rid, name in skel:
                        if rid in local:
                            names.setdefault(name, set()).add(local[rid])
                    records[key] = {"key": key, "prompt_version": s["prompt_version"] or HOST_PROMPT_VERSION,
                                    "skeleton": [{"name": n, "rounds": sorted(v)} for n, v in names.items()],
                                    "notes": [{"text": n["text"], "rounds": n["rounds"]} for n in notes
                                              if n["session_id"] == s["session_id"]]}
        qdate = question_date if isinstance(question_date, str) else lme_date(utc_iso(question_date or _utcnow()))
        item = {"item_id": user_id, "bench": "longmemeval", "qtype": "", "question": question,
                "question_date": qdate, "answer": "", "abstention": False, "origins": origins}
        return _Corpus(item, rounds, records if origins else None, labels, note_source)

    def _doc_emb(self, texts: list[str]) -> dict[str, np.ndarray]:
        return embed_missing(self.store, self.embedder, texts)

    def _round_vectors(self, corpus: _Corpus) -> np.ndarray:
        emb = self._doc_emb([o["text"] for o in corpus.item["origins"]])
        return np.stack([emb[text_key(o["text"])] for o in corpus.item["origins"]])

    def _view(self, corpus: _Corpus, cfg: FastConfig) -> ItemView:
        """The model view if every session has current records, else the lexical view without notes; both over the
        stored embeddings (missing ones are computed and stored first). The item carries this call's question."""
        item, recs = corpus.item, corpus.records
        mode = "model" if recs is not None else "lex"
        notes = cfg.notes if mode == "model" else False
        emb = self._doc_emb(ItemView.needed_texts(item, recs, mode, notes))
        return ItemView.build(item, recs, self.embedder, mode, notes=notes, doc_emb=emb)
