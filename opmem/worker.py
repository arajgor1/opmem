"""Background write-time worker: one daemon thread that processes pending sessions.

For each session it embeds the rounds (so `search` finds them without embedding on the query path) and, when a chat
model is configured, runs `opmem.writetime.write_session` (notes and a name skeleton, stored with the write-time
`prompt_version`) and embeds the notes. Without a model the session is simply marked processed: the lexical skeleton
is derived from the text when a view is built. A session whose notes the host wrote (`host-v1`, see `Memory.add`) is
only embedded: the worker never calls `write_session` for it and never replaces its record. A failure marks the session `failed` (error class name only, never text)
and the session stays served by lexical retrieval; nothing is lost. `flush` blocks until the queue is empty.
"""
from __future__ import annotations

import queue
import threading

import numpy as np

from .embed import Embedder, text_key
from .llm import ChatModel
from .store import HOST_PROMPT_VERSION, Store, embedder_name, lme_date
from .writetime import WRITE_PROMPT_VERSION, session_key, write_session


def embed_missing(store: Store, embedder: Embedder, texts: list[str]) -> dict[str, np.ndarray]:
    """Vectors (by text hash) of `texts`: stored ones are read, the others embedded and stored."""
    name = embedder_name(embedder)
    hashes = {text_key(t): t for t in texts}
    have = store.get_embeddings(name, hashes)
    todo = [t for h, t in hashes.items() if h not in have]
    if todo:
        new = {text_key(t): np.asarray(v, np.float32) for t, v in zip(todo, embedder.embed_docs(todo))}
        store.put_embeddings(name, new)
        have.update(new)
    return have


def process_session(store: Store, embedder: Embedder, chat: ChatModel | None, user_id: str, session_id: str) -> None:
    """Embed one session's rounds and, with a model, write its notes and skeleton. Raises on failure."""
    got = store.session_texts(user_id, session_id)
    if got is None:
        return
    ts, rows = got
    texts = [t for _, t in rows]
    date = lme_date(ts)
    key = session_key(date, texts)
    embed_missing(store, embedder, texts)
    if store.session_version(user_id, session_id) == HOST_PROMPT_VERSION:
        return
    notes: list[dict] = []
    skeleton: dict[int, list[str]] = {}
    version = WRITE_PROMPT_VERSION if chat is not None else None
    emb: dict[str, np.ndarray] = {}
    if chat is not None and texts:
        rec = write_session(chat, date, texts)
        notes, version = rec["notes"], rec["prompt_version"]
        for e in rec["skeleton"]:
            for j in e["rounds"]:
                skeleton.setdefault(rows[j - 1][0], []).append(e["name"])
        note_texts = [n["text"] for n in notes]
        if note_texts:
            vecs = embedder.embed_docs(note_texts)
            emb = {text_key(t): np.asarray(v, np.float32) for t, v in zip(note_texts, vecs)}
    store.save_record(user_id, session_id, key, version, notes, skeleton, embedder_name(embedder), emb)


class Worker:
    """The background thread and its queue. `submit` is idempotent for sessions already queued."""

    def __init__(self, store: Store, embedder: Embedder, chat: ChatModel | None) -> None:
        self.store, self.embedder, self.chat = store, embedder, chat
        self._q: queue.Queue = queue.Queue()
        self._queued: set[tuple[str, str]] = set()
        self._cv = threading.Condition()
        self._outstanding = 0
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="opmem-worker", daemon=True)
        self._thread.start()

    def submit(self, user_id: str, session_id: str) -> None:
        with self._cv:
            if self._stop or (user_id, session_id) in self._queued:
                return
            self._queued.add((user_id, session_id))
            self._outstanding += 1
        self._q.put((user_id, session_id))

    def flush(self, timeout: float | None = None) -> bool:
        """Block until every submitted session has been handled; False if `timeout` seconds passed first."""
        with self._cv:
            return self._cv.wait_for(lambda: self._outstanding == 0, timeout)

    def close(self, wait: bool = True) -> None:
        """Stop the thread. With `wait` the queue is drained first; otherwise queued sessions stay pending in the file
        and are picked up the next time the memory is opened."""
        if wait:
            self.flush()
        with self._cv:
            self._stop = True
        self._q.put(None)
        self._thread.join(timeout=30 if wait else 2)

    def _run(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                return
            with self._cv:
                self._queued.discard(job)            # a submit while this runs queues the session again
            try:
                if not self._stop:
                    self._handle(*job)
            finally:
                with self._cv:
                    self._outstanding -= 1
                    self._cv.notify_all()

    def _handle(self, user_id: str, session_id: str) -> None:
        try:
            process_session(self.store, self.embedder, self.chat, user_id, session_id)
        except Exception as e:                       # never lose data: keep the session, serve it lexically
            try:
                self.store.mark_failed(user_id, session_id, type(e).__name__)
            except Exception:                        # the store itself is gone (closing)
                pass
