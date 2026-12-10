"""The library's storage: one SQLite file, no server.

Tables: sessions, rounds, notes, skeleton (model-written names), embeddings (float32 blobs keyed by text hash and
embedder name), two FTS5 tables (rounds and notes, rowid = row id) and meta (schema version). `PRAGMA secure_delete`
is always on, and `delete` ends with an FTS optimize and `VACUUM`, so no deleted text stays in the file.
One connection guarded by a re-entrant lock serves every thread; `tx()` groups statements into one transaction.
Public ids are the integer ids of rounds (`memory_id` / `source_id`). Nothing here logs or prints stored text.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .embed import text_key

SCHEMA_VERSION = 2        # 2: notes.source ('model' | 'host'), added by a migration to files written by alpha 1
HOST_PROMPT_VERSION = "host-v1"   # write-time record of a session whose notes the host model wrote through `remember`
MAX_ATTEMPTS = 3          # write-time attempts per session before it is left failed until `retry_failed`
_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, session_id TEXT NOT NULL, timestamp TEXT NOT NULL,
  metadata TEXT NOT NULL DEFAULT '{}', status TEXT NOT NULL DEFAULT 'pending', error TEXT,
  writetime_key TEXT, prompt_version TEXT, attempts INTEGER NOT NULL DEFAULT 0, UNIQUE (user_id, session_id));
CREATE TABLE IF NOT EXISTS rounds (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, session_id TEXT NOT NULL, local_index INTEGER NOT NULL,
  text TEXT NOT NULL, text_hash TEXT NOT NULL, timestamp TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS rounds_user ON rounds (user_id, session_id);
CREATE INDEX IF NOT EXISTS rounds_hash ON rounds (text_hash);
CREATE TABLE IF NOT EXISTS notes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, session_id TEXT NOT NULL, text TEXT NOT NULL,
  text_hash TEXT NOT NULL, rounds TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'model');
CREATE INDEX IF NOT EXISTS notes_user ON notes (user_id, session_id);
CREATE INDEX IF NOT EXISTS notes_hash ON notes (text_hash);
CREATE TABLE IF NOT EXISTS skeleton (
  user_id TEXT NOT NULL, round_id INTEGER NOT NULL, key TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS skeleton_user ON skeleton (user_id, round_id);
CREATE TABLE IF NOT EXISTS embeddings (
  text_hash TEXT NOT NULL, model TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL, PRIMARY KEY (text_hash, model));
CREATE VIRTUAL TABLE IF NOT EXISTS fts_rounds USING fts5(text);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_notes USING fts5(text);
"""


def utc_iso(ts: datetime | str | None = None) -> str:
    """A timestamp as UTC ISO 8601 text with seconds ('now' for None). Naive datetimes and strings are taken as UTC."""
    if ts is None:
        d = datetime.now(timezone.utc)
    elif isinstance(ts, datetime):
        d = ts
    elif isinstance(ts, str):
        try:
            d = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
        except ValueError as e:
            raise ValueError(f"timestamp {ts!r} is not an ISO 8601 date or datetime") from e
    else:
        raise TypeError(f"timestamp must be a datetime, an ISO string or None, got {type(ts).__name__}")
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def lme_date(iso: str) -> str:
    """A stored timestamp as LongMemEval writes dates: 'YYYY/MM/DD (Ddd) HH:MM' (UTC)."""
    d = datetime.fromisoformat(iso)
    return f"{d:%Y/%m/%d} ({_DAYS[d.weekday()]}) {d:%H:%M}"


def embedder_name(embedder: object) -> str:
    """Name under which an embedder's vectors are stored."""
    return str(getattr(embedder, "model_name", None) or type(embedder).__name__)


class Store:
    """SQLite storage of sessions, rounds, notes, skeleton keys and embeddings; safe to share between threads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._depth = 0
        self._db: sqlite3.Connection | None = sqlite3.connect(str(self.path), check_same_thread=False, timeout=60,
                                                               isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA secure_delete=ON")
        with self.tx():
            for stmt in filter(None, (s.strip() for s in _SCHEMA.split(";"))):
                self._db.execute(stmt)
            row = self._db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if row is None:
                self._db.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
            elif int(row[0]) > SCHEMA_VERSION:
                raise RuntimeError(f"{self.path} has schema version {row[0]}, this opmem knows {SCHEMA_VERSION}")
            self._migrate(row)
        try:                                       # FTS5 'secure-delete' (SQLite >= 3.42): zero removed index entries
            for t in ("fts_rounds", "fts_notes"):
                self._db.execute(f"INSERT INTO {t}({t}, rank) VALUES ('secure-delete', 1)")
        except sqlite3.Error:
            pass

    def _migrate(self, version_row: sqlite3.Row | None) -> None:
        """Bring a file written by an older opmem up to SCHEMA_VERSION (inside the opening transaction). Version 1 ->
        2: the notes table gets `source`; every existing note was written by a model."""
        cols = {r["name"] for r in self._db.execute("PRAGMA table_info(notes)")}
        if "source" not in cols:
            self._db.execute("ALTER TABLE notes ADD COLUMN source TEXT NOT NULL DEFAULT 'model'")
        if version_row is not None and int(version_row[0]) < SCHEMA_VERSION:
            self._db.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(SCHEMA_VERSION),))

    # ------------------------------------------------------------------ plumbing
    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """One transaction under the lock (nested calls join the outer one)."""
        with self._lock:
            if self._db is None:
                raise RuntimeError("the store is closed")
            outer = self._depth == 0
            if outer:
                self._db.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield self._db
            except BaseException:
                self._depth -= 1
                if outer:
                    self._db.execute("ROLLBACK")
                raise
            self._depth -= 1
            if outer:
                self._db.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    # ------------------------------------------------------------------ writing
    def add_rounds(self, user_id: str, session_id: str, texts: list[str], timestamp: str, metadata: dict,
                   host: dict | None = None) -> list[int]:
        """Append rounds to a session (created if new). The session's date is that of its first add. An append resets
        the session to pending and drops its derived notes and skeleton, except for a session whose record is the
        host's (`host-v1`): that keeps its notes and names and stays processed. `host` ({notes: [str], names: [str],
        model: embedder name, embeddings: {text hash: vector}}) makes the session's record the host's in the same
        transaction: the notes are appended (an exact repeat of a stored host note is skipped), each name is linked
        to the rounds of this call that mention it (all of this call's rounds if none does), the note vectors are
        stored, and the session is marked processed. Returns the new round ids."""
        meta = json.dumps(metadata or {}, ensure_ascii=False)
        with self.tx() as db:
            row = db.execute("SELECT timestamp, prompt_version FROM sessions WHERE user_id=? AND session_id=?",
                             (user_id, session_id)).fetchone()
            keep_host = row is not None and row["prompt_version"] == HOST_PROMPT_VERSION
            if row is None:
                db.execute("INSERT INTO sessions (user_id, session_id, timestamp, metadata) VALUES (?,?,?,?)",
                           (user_id, session_id, timestamp, meta))
                ts, start = timestamp, 0
            else:
                ts = row["timestamp"]
                start = db.execute("SELECT COALESCE(MAX(local_index) + 1, 0) FROM rounds WHERE user_id=? AND "
                                   "session_id=?", (user_id, session_id)).fetchone()[0]
                if not keep_host:
                    self._reset_derived(db, user_id, [session_id])
            ids = []
            for i, t in enumerate(texts):
                cur = db.execute("INSERT INTO rounds (user_id, session_id, local_index, text, text_hash, timestamp, "
                                 "metadata) VALUES (?,?,?,?,?,?,?)",
                                 (user_id, session_id, start + i, t, text_key(t), ts, meta))
                db.execute("INSERT INTO fts_rounds (rowid, text) VALUES (?,?)", (cur.lastrowid, t))
                ids.append(int(cur.lastrowid))
            if host is not None or keep_host:
                self._write_host(db, user_id, session_id, ids, texts, host or {})
            return ids

    def _write_host(self, db: sqlite3.Connection, user_id: str, session_id: str, new_ids: list[int],
                    new_texts: list[str], host: dict) -> None:
        """Store host-written notes and name links for the rounds just added and mark the session processed with the
        host's record, keyed to the session's content as it now is."""
        from .text import mentions, normalize_key
        have = {r["text"] for r in db.execute("SELECT text FROM notes WHERE user_id=? AND session_id=? AND "
                                              "source='host'", (user_id, session_id))}
        for text in host.get("notes", []):
            if text in have:
                continue
            have.add(text)
            cur = db.execute("INSERT INTO notes (user_id, session_id, text, text_hash, rounds, source) "
                             "VALUES (?,?,?,?,?,'host')", (user_id, session_id, text, text_key(text), "[]"))
            db.execute("INSERT INTO fts_notes (rowid, text) VALUES (?,?)", (cur.lastrowid, text))
        for name in dict.fromkeys(host.get("names", [])):
            key = normalize_key(name)
            hit = [rid for rid, t in zip(new_ids, new_texts) if mentions(t, key)] or new_ids
            for rid in hit:
                db.execute("INSERT INTO skeleton (user_id, round_id, key) VALUES (?,?,?)", (user_id, rid, name))
        self.put_embeddings(host.get("model", ""), host.get("embeddings") or {})
        self._mark_host_processed(db, user_id, session_id)

    @staticmethod
    def _mark_host_processed(db: sqlite3.Connection, user_id: str, session_id: str) -> None:
        """Processed, with the host's record, keyed to the session's current content."""
        from .writetime import session_key
        ts = db.execute("SELECT timestamp FROM sessions WHERE user_id=? AND session_id=?",
                        (user_id, session_id)).fetchone()["timestamp"]
        rows = Store._session_rounds(db, user_id, session_id)
        key = session_key(lme_date(ts), [r["text"] for r in rows])
        db.execute("UPDATE sessions SET status='processed', error=NULL, writetime_key=?, prompt_version=?, attempts=0 "
                   "WHERE user_id=? AND session_id=?", (key, HOST_PROMPT_VERSION, user_id, session_id))

    def _reset_derived(self, db: sqlite3.Connection, user_id: str, session_ids: list[str]) -> None:
        """Drop the notes, skeleton keys and write-time state of sessions; they become pending. The embeddings of the
        dropped notes go too, unless a remaining round or note holds the same text."""
        hashes: set[str] = set()
        for sid in session_ids:
            for r in db.execute("SELECT id, text_hash FROM notes WHERE user_id=? AND session_id=?",
                                (user_id, sid)).fetchall():
                db.execute("DELETE FROM fts_notes WHERE rowid=?", (r["id"],))
                hashes.add(r["text_hash"])
            db.execute("DELETE FROM notes WHERE user_id=? AND session_id=?", (user_id, sid))
            db.execute("DELETE FROM skeleton WHERE user_id=? AND round_id IN "
                       "(SELECT id FROM rounds WHERE user_id=? AND session_id=?)", (user_id, user_id, sid))
            db.execute("UPDATE sessions SET status='pending', error=NULL, writetime_key=NULL, prompt_version=NULL, "
                       "attempts=0 WHERE user_id=? AND session_id=?", (user_id, sid))
        self._gc_embeddings(db, hashes)

    @staticmethod
    def _gc_embeddings(db: sqlite3.Connection, hashes: set[str]) -> None:
        """Delete the embeddings of the given text hashes that no remaining round or note holds (indexed lookups)."""
        for h in hashes:
            db.execute("DELETE FROM embeddings WHERE text_hash=? AND NOT EXISTS (SELECT 1 FROM rounds WHERE "
                       "text_hash=?) AND NOT EXISTS (SELECT 1 FROM notes WHERE text_hash=?)", (h, h, h))

    def save_record(self, user_id: str, session_id: str, expected_key: str, prompt_version: str | None,
                    notes: list[dict], skeleton: dict[int, list[str]], model: str = "",
                    embeddings: dict[str, np.ndarray] | None = None) -> bool:
        """Store a session's write-time result if its content still has `expected_key` (computed by the caller from
        the date and round texts it processed). `notes` are {text, rounds (local, 1-based)}; `skeleton` maps round id
        to names; `embeddings` (by text hash, under embedder name `model`) are stored too. prompt_version None means
        'processed without a model'. Returns False (nothing stored) when the
        session changed or vanished meanwhile."""
        from .writetime import session_key
        with self.tx() as db:
            s = db.execute("SELECT timestamp, prompt_version FROM sessions WHERE user_id=? AND session_id=?",
                           (user_id, session_id)).fetchone()
            if s is None or s["prompt_version"] == HOST_PROMPT_VERSION:       # a host-written record is never replaced
                return False
            rows = self._session_rounds(db, user_id, session_id)
            if session_key(lme_date(s["timestamp"]), [r["text"] for r in rows]) != expected_key:
                return False
            self._reset_derived(db, user_id, [session_id])
            have = {r["id"] for r in rows}
            for n in notes:
                cur = db.execute("INSERT INTO notes (user_id, session_id, text, text_hash, rounds) VALUES (?,?,?,?,?)",
                                 (user_id, session_id, n["text"], text_key(n["text"]), json.dumps(n["rounds"])))
                db.execute("INSERT INTO fts_notes (rowid, text) VALUES (?,?)", (cur.lastrowid, n["text"]))
            for rid, names in skeleton.items():
                if rid in have:
                    for k in names:
                        db.execute("INSERT INTO skeleton (user_id, round_id, key) VALUES (?,?,?)", (user_id, rid, k))
            self.put_embeddings(model, embeddings or {})
            db.execute("UPDATE sessions SET status='processed', error=NULL, writetime_key=?, prompt_version=? "
                       "WHERE user_id=? AND session_id=?", (expected_key, prompt_version, user_id, session_id))
            return True

    def mark_failed(self, user_id: str, session_id: str, error: str) -> None:
        """Mark a session failed (kept, served by lexical retrieval) and count the attempt; `error` is an exception
        class name."""
        with self.tx() as db:
            db.execute("UPDATE sessions SET status='failed', error=?, attempts=attempts+1 WHERE user_id=? AND "
                       "session_id=?",
                       (error[:100], user_id, session_id))

    def put_embeddings(self, model: str, vecs: dict[str, np.ndarray], replace: bool = False) -> int:
        """Store vectors by text hash (existing rows are kept unless `replace`). A vector whose text no round or note
        holds any more
        (deleted meanwhile) is dropped, so a late write cannot bring a forgotten text's trace back. Returns how many
        vectors were kept (new or already stored)."""
        kept = 0
        with self.tx() as db:
            for h, v in vecs.items():
                if not db.execute("SELECT 1 FROM rounds WHERE text_hash=? UNION ALL SELECT 1 FROM notes WHERE "
                                  "text_hash=? LIMIT 1", (h, h)).fetchone():
                    continue
                a = np.asarray(v, np.float32)
                if a.ndim != 1:
                    raise ValueError("an embedding must be a 1-D vector")
                verb = "REPLACE" if replace else "IGNORE"
                db.execute(f"INSERT OR {verb} INTO embeddings VALUES (?,?,?,?)",
                           (h, model, int(a.shape[0]), a.tobytes()))
                kept += 1
        return kept

    # ------------------------------------------------------------------ reading
    @staticmethod
    def _session_rounds(db: sqlite3.Connection, user_id: str, session_id: str) -> list[sqlite3.Row]:
        return db.execute("SELECT id, text FROM rounds WHERE user_id=? AND session_id=? ORDER BY local_index, id",
                          (user_id, session_id)).fetchall()

    def session_version(self, user_id: str, session_id: str) -> str | None:
        """The write-time prompt version recorded for a session (None if unprocessed, processed without a model, or
        absent)."""
        with self.tx() as db:
            row = db.execute("SELECT prompt_version FROM sessions WHERE user_id=? AND session_id=?",
                             (user_id, session_id)).fetchone()
        return row["prompt_version"] if row else None

    def session_texts(self, user_id: str, session_id: str) -> tuple[str, list[tuple[int, str]]] | None:
        """(timestamp, [(round id, text)]) of a session in order, or None if it does not exist."""
        with self.tx() as db:
            s = db.execute("SELECT timestamp FROM sessions WHERE user_id=? AND session_id=?",
                           (user_id, session_id)).fetchone()
            if s is None:
                return None
            return s["timestamp"], [(r["id"], r["text"]) for r in self._session_rounds(db, user_id, session_id)]

    def user_sessions(self, user_id: str) -> list[dict]:
        """The user's sessions, oldest first (timestamp, then creation order)."""
        with self.tx() as db:
            rows = db.execute("SELECT * FROM sessions WHERE user_id=? ORDER BY timestamp, seq", (user_id,)).fetchall()
        return [{**dict(r), "metadata": json.loads(r["metadata"])} for r in rows]

    def user_rounds(self, user_id: str) -> list[dict]:
        """The user's rounds in corpus order: sessions oldest first, rounds in session order."""
        with self.tx() as db:
            rows = db.execute("SELECT r.id, r.session_id, r.local_index, r.text, r.timestamp, r.metadata FROM rounds r "
                              "JOIN sessions s ON s.user_id=r.user_id AND s.session_id=r.session_id WHERE r.user_id=? "
                              "ORDER BY s.timestamp, s.seq, r.local_index, r.id", (user_id,)).fetchall()
        return [{**dict(r), "metadata": json.loads(r["metadata"])} for r in rows]

    def user_notes(self, user_id: str) -> list[dict]:
        """The user's notes: {id, session_id, text, rounds (local, 1-based), source ('model' | 'host')}, in creation
        order."""
        with self.tx() as db:
            rows = db.execute("SELECT id, session_id, text, rounds, source FROM notes WHERE user_id=? ORDER BY id",
                              (user_id,)).fetchall()
        return [{**dict(r), "rounds": json.loads(r["rounds"])} for r in rows]

    def user_skeleton(self, user_id: str) -> list[tuple[int, str]]:
        """(round id, model-written name) pairs of the user."""
        with self.tx() as db:
            rows = db.execute("SELECT round_id, key FROM skeleton WHERE user_id=? ORDER BY rowid",
                              (user_id,)).fetchall()
        return [(r["round_id"], r["key"]) for r in rows]

    def embedding_dim(self, model: str) -> int | None:
        """Dimension of the vectors stored under an embedder name, or None if there are none."""
        with self.tx() as db:
            row = db.execute("SELECT dim FROM embeddings WHERE model=? LIMIT 1", (model,)).fetchone()
        return int(row["dim"]) if row else None

    def get_embeddings(self, model: str, hashes: Iterable[str]) -> dict[str, np.ndarray]:
        """Stored vectors of the given text hashes under an embedder name."""
        want = list(dict.fromkeys(hashes))
        out: dict[str, np.ndarray] = {}
        with self.tx() as db:
            for i in range(0, len(want), 500):
                part = want[i:i + 500]
                q = ",".join("?" * len(part))
                for r in db.execute(f"SELECT text_hash, vec FROM embeddings WHERE model=? AND text_hash IN ({q})",
                                    [model, *part]):
                    out[r["text_hash"]] = np.frombuffer(r["vec"], np.float32).copy()
        return out

    def keyword_search(self, user_id: str, query: str, limit: int) -> list[dict]:
        """FTS5 BM25 search over rounds and notes: [{id, score}] best first. A note hit counts for the rounds it cites
        (local numbers resolved within its session); a round's score is the best of its own and its notes'."""
        toks = re.findall(r"\w+", query)
        if not toks or limit <= 0:
            return []
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in toks)
        best: dict[int, float] = {}
        with self.tx() as db:
            for r in db.execute("SELECT r.id AS id, bm25(fts_rounds) AS b FROM fts_rounds JOIN rounds r ON "
                                "r.id=fts_rounds.rowid WHERE fts_rounds MATCH ? AND r.user_id=?", (match, user_id)):
                best[r["id"]] = max(best.get(r["id"], float("-inf")), -r["b"])
            for n in db.execute("SELECT n.session_id AS sid, n.rounds AS rs, bm25(fts_notes) AS b FROM fts_notes JOIN "
                                "notes n ON n.id=fts_notes.rowid WHERE fts_notes MATCH ? AND n.user_id=?",
                                (match, user_id)):
                ids = [r["id"] for r in self._session_rounds(db, user_id, n["sid"])]
                for j in json.loads(n["rs"]):
                    if 1 <= j <= len(ids):
                        best[ids[j - 1]] = max(best.get(ids[j - 1], float("-inf")), -n["b"])
        top = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        return [{"id": i, "score": float(s)} for i, s in top]

    def export_user(self, user_id: str) -> dict:
        """Everything stored for a user as plain data (no embeddings)."""
        sessions = self.user_sessions(user_id)
        rounds = self.user_rounds(user_id)
        notes = self.user_notes(user_id)
        skel = self.user_skeleton(user_id)
        by_session: dict[str, list[dict]] = {}
        for r in rounds:
            by_session.setdefault(r["session_id"], []).append(r)
        out = []
        for s in sessions:
            rs = by_session.get(s["session_id"], [])
            ids = [r["id"] for r in rs]
            names: dict[str, list[int]] = {}
            for rid, k in skel:
                if rid in ids:
                    names.setdefault(k, []).append(rid)
            out.append({"session_id": s["session_id"], "timestamp": s["timestamp"], "metadata": s["metadata"],
                        "status": s["status"],
                        "rounds": [{"id": r["id"], "text": r["text"], "timestamp": r["timestamp"],
                                    "metadata": r["metadata"]} for r in rs],
                        "notes": [{"id": n["id"], "text": n["text"], "source": n["source"],
                                   "rounds": [ids[j - 1] for j in n["rounds"] if 1 <= j <= len(ids)]}
                                  for n in notes if n["session_id"] == s["session_id"]],
                        "skeleton": [{"name": k, "rounds": v} for k, v in names.items()]})
        return {"user_id": user_id, "sessions": out}

    def stats(self, user_id: str | None = None) -> dict:
        """Counts of sessions (by status), rounds and notes (in all and by source: model-written or host-written), and
        of failed sessions by error class, for one user or the whole file."""
        w, a = ("WHERE user_id=?", (user_id,)) if user_id is not None else ("", ())
        with self.tx() as db:
            st = {r["status"]: r["n"] for r in
                  db.execute(f"SELECT status, COUNT(*) n FROM sessions {w} GROUP BY status", a)}
            cond = (w + " AND") if w else "WHERE"
            errs = {r["error"] or "unknown": r["n"] for r in db.execute(
                f"SELECT error, COUNT(*) n FROM sessions {cond} status='failed' GROUP BY error", a)}
            return {"sessions": sum(st.values()), "pending": st.get("pending", 0), "processed": st.get("processed", 0),
                    "failed": st.get("failed", 0), "errors": errs,
                    "rounds": db.execute(f"SELECT COUNT(*) FROM rounds {w}", a).fetchone()[0],
                    "notes": db.execute(f"SELECT COUNT(*) FROM notes {w}", a).fetchone()[0],
                    "notes_by_source": {src: db.execute(f"SELECT COUNT(*) FROM notes {cond} source=?",
                                                        (*a, src)).fetchone()[0] for src in ("model", "host")}}

    def retry_failed(self, user_id: str | None = None) -> list[tuple[str, str]]:
        """Reset failed sessions (of one user or all) to pending with a fresh attempt count; returns them."""
        w, a = ("AND user_id=?", (user_id,)) if user_id is not None else ("", ())
        with self.tx() as db:
            rows = [(r["user_id"], r["session_id"]) for r in
                    db.execute(f"SELECT user_id, session_id FROM sessions WHERE status='failed' {w} ORDER BY seq", a)]
            db.execute(f"UPDATE sessions SET status='pending', error=NULL, attempts=0 WHERE status='failed' {w}", a)
        return rows

    def sessions_to_process(self, with_model: bool, max_attempts: int = MAX_ATTEMPTS) -> list[tuple[str, str]]:
        """(user, session) pairs the worker should handle: pending ones, and with a model also those processed without
        a model and those that failed fewer than `max_attempts` times."""
        cond = "status='pending'"
        if with_model:
            cond += (" OR (status='processed' AND prompt_version IS NULL)"
                     f" OR (status='failed' AND attempts < {int(max_attempts)})")
        with self.tx() as db:
            return [(r["user_id"], r["session_id"]) for r in
                    db.execute(f"SELECT user_id, session_id FROM sessions WHERE {cond} ORDER BY seq")]

    # ------------------------------------------------------------------ forgetting
    def delete(self, user_id: str, session_id: str | None = None,
               memory_id: int | None = None) -> tuple[int, list[str]]:
        """Hard delete: a round (memory_id), a session, or all of the user's data. Removes rounds, FTS entries, notes,
        skeleton keys and the embeddings no remaining row uses, resets the touched sessions that remain to pending
        (their notes may quote what was deleted), then optimizes the FTS indexes and VACUUMs the file. Returns
        (rounds deleted, remaining sessions to re-process).

        Host-written notes (`host-v1` sessions) go with their session or user, but deleting one round of such a
        session keeps the session's notes and the name links of its other rounds: the store cannot rewrite what the host
        wrote, so a note may still quote the deleted round (forget the session to remove its notes). The session stays
        processed and is not re-processed."""
        with self.tx() as db:
            if memory_id is not None:
                rows = db.execute("SELECT id, session_id, text_hash FROM rounds WHERE user_id=? AND id=?"
                                  + (" AND session_id=?" if session_id is not None else ""),
                                  (user_id, memory_id) + ((session_id,) if session_id is not None else ())).fetchall()
                touched = sorted({r["session_id"] for r in rows})
            else:
                q, a = (("WHERE user_id=? AND session_id=?", (user_id, session_id)) if session_id is not None
                        else ("WHERE user_id=?", (user_id,)))
                rows = db.execute(f"SELECT id, session_id, text_hash FROM rounds {q}", a).fetchall()
                touched = sorted({r["session_id"] for r in db.execute(f"SELECT session_id FROM sessions {q}", a)})
            host = {sid for sid in touched if memory_id is not None and
                    self.session_version(user_id, sid) == HOST_PROMPT_VERSION}
            self._reset_derived(db, user_id, [sid for sid in touched if sid not in host])
            for r in rows:
                db.execute("DELETE FROM fts_rounds WHERE rowid=?", (r["id"],))
                db.execute("DELETE FROM skeleton WHERE user_id=? AND round_id=?", (user_id, r["id"]))
                db.execute("DELETE FROM rounds WHERE id=?", (r["id"],))
            self._gc_embeddings(db, {r["text_hash"] for r in rows})
            remaining = []
            for sid in touched:
                n = db.execute("SELECT COUNT(*) FROM rounds WHERE user_id=? AND session_id=?",
                               (user_id, sid)).fetchone()[0]
                if memory_id is None or n == 0:
                    if sid in host:
                        self._reset_derived(db, user_id, [sid])          # nothing left to describe: its notes go too
                    db.execute("DELETE FROM sessions WHERE user_id=? AND session_id=?", (user_id, sid))
                elif sid in host:
                    self._mark_host_processed(db, user_id, sid)          # same notes, key of the remaining content
                else:
                    remaining.append(sid)
            n_deleted = len(rows)
        with self._lock:
            for t in ("fts_rounds", "fts_notes"):
                self._db.execute(f"INSERT INTO {t}({t}) VALUES ('optimize')")
            self._db.execute("VACUUM")
        return n_deleted, remaining
