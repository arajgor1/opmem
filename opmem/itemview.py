"""Per-item indexes of the fast designs (docs/FAST_DESIGNS.md, "Indexes per item"), built once and untimed.

An `ItemView` holds
- the round index: opmem.index.ItemIndex.from_item, the index RAG and OPM-R use (same texts, same math);
- the unit index (notes on): the same hybrid scoring over the item's rounds followed by the write-time note lines;
  units 0..n-1 are the rounds, units n.. the notes. A note hit stands for the rounds it cites; a note citing no round
  stands for the top 2 rounds of its session by BM25 against the question (resolved per question);
- the skeleton index: normalized key -> sorted round ids (lexical entities and alias keys, plus the model's names in
  model mode), with idf, the question's keys, expansion, ranking and fuzzy key lookup adapted from the research code's
  skeleton index.

Write-time records are keyed by session content (opmem.writetime.session_key) and carry LOCAL round numbers; `build`
maps them to this item's global round ids. Document embeddings may be passed in keyed by `opmem.embed.text_key`;
`needed_texts` says which texts a build embeds.
"""
from __future__ import annotations

import difflib
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from .core.text import QUESTION_STOP, SENT_START_STOP, alias_keys, lexical_entities
from .embed import Embedder, text_key
from .index import ItemIndex
from .store import HOST_PROMPT_VERSION
from .text import normalize_key
from .writetime import WRITE_PROMPT_VERSION, lexical_skeleton, session_key

FANOUT_CAP = 6
RANK_WEIGHTS = {"seed": 1.0, "hop": 0.1, "entity": 0.5}
NOTE_FALLBACK_ROUNDS = 2
NOTES_HEADER = "Session notes (written when the session was stored; check them against the excerpts):"
ACCEPTED_VERSIONS = (WRITE_PROMPT_VERSION, HOST_PROMPT_VERSION)    # model-written (write-v2) or host-written notes


def _check_version(rec: dict) -> None:
    if rec.get("prompt_version") not in ACCEPTED_VERSIONS:
        raise ValueError(f"write-time record has prompt_version {rec.get('prompt_version')!r}, "
                         f"expected one of {ACCEPTED_VERSIONS}")


def item_sessions(item: dict) -> list[dict]:
    """The item's sessions in order of first appearance: {sid, date, oids, texts, key}."""
    by: dict[str, list[int]] = {}
    for o in item["origins"]:
        by.setdefault(o["sid"], []).append(o["oid"])
    out = []
    for sid, oids in by.items():
        texts = [item["origins"][i]["text"] for i in oids]
        date = item["origins"][oids[0]]["date"]
        out.append({"sid": sid, "date": date, "oids": oids, "texts": texts, "key": session_key(date, texts)})
    return out


@dataclass
class Note:
    sid: str
    date: str
    text: str
    rounds: list[int]                    # global round ids cited (may be empty)


@dataclass
class Retrieval:
    """One question's retrieval over the unit index."""
    unit_order: list[int]                # all units, best first
    round_scores: np.ndarray             # per round in [0, 1]: max of its own score and the notes citing it
    note_rounds: dict[int, list[int]]    # note index -> rounds it stands for (resolved for this question)


@dataclass
class ItemView:
    item: dict
    mode: str
    notes_on: bool
    round_ix: ItemIndex
    unit_ix: ItemIndex
    notes: list[Note]
    skeletons: list[list[str]]
    entity_index: dict[str, list[int]]
    sessions: list[dict] = field(default_factory=list)
    notes_requested: bool = False        # the `notes` argument of build (False for every lex view)

    # ------------------------------------------------------------------ build
    @staticmethod
    def needed_texts(item: dict, records_by_key: Mapping[str, dict] | None, mode: str = "model",
                     notes: bool = True) -> list[str]:
        """Unique texts a build embeds: the rounds, then the note lines (model mode with notes on)."""
        texts = [o["text"] for o in item["origins"]]
        if mode == "model" and notes:
            texts += [n.text for n in ItemView._notes(item, records_by_key or {})]
        return list(dict.fromkeys(texts))

    @staticmethod
    def _notes(item: dict, records: Mapping[str, dict]) -> list[Note]:
        out = []
        for s in item_sessions(item):
            rec = records.get(s["key"])
            if rec is None:
                raise ValueError(f"no write-time record for session {s['sid']} (key {s['key'][:12]})")
            _check_version(rec)
            for n in rec["notes"]:
                rs = sorted({s["oids"][j - 1] for j in n["rounds"] if 1 <= j <= len(s["oids"])})
                out.append(Note(s["sid"], s["date"], n["text"], rs))
        return out

    @classmethod
    def build(cls, item: dict, records_by_key: Mapping[str, dict] | None, embedder: Embedder, mode: str = "model",
              notes: bool = True, doc_emb: Mapping[str, np.ndarray] | None = None) -> "ItemView":
        if mode not in ("model", "lex"):
            raise ValueError(f"mode must be 'model' or 'lex', got {mode!r}")
        records = records_by_key or {}
        sessions = item_sessions(item)
        round_texts = [o["text"] for o in item["origins"]]
        note_list = cls._notes(item, records) if (mode == "model" and notes) else []
        texts = round_texts + [n.text for n in note_list]
        vecs = _vectors(texts, embedder, doc_emb)
        n = len(round_texts)
        round_ix = ItemIndex.from_item(item, embedder, vecs[:n])
        unit_ix = ItemIndex(texts, embedder, vecs) if note_list else round_ix
        names: list[set[str]] = [set() for _ in range(n)]
        if mode == "model":
            for s in sessions:
                rec = records.get(s["key"])
                if rec is None:
                    raise ValueError(f"no write-time record for session {s['sid']} (key {s['key'][:12]})")
                _check_version(rec)
                for e in rec["skeleton"]:
                    for j in e["rounds"]:
                        if 1 <= j <= len(s["oids"]):
                            names[s["oids"][j - 1]].add(normalize_key(e["name"]))
        skeletons: list[list[str]] = []
        entity_index: dict[str, list[int]] = {}
        for o in range(n):
            keys = set(lexical_skeleton(round_texts[o])) | {k for k in names[o] if k}
            for k in list(names[o]):
                keys |= alias_keys(k)
            ks = sorted(k for k in keys if k)
            skeletons.append(ks)
            for k in ks:
                entity_index.setdefault(k, []).append(o)
        return cls(item, mode, bool(note_list), round_ix, unit_ix, note_list, skeletons, entity_index, sessions,
                   notes_requested=(mode == "model" and notes))

    # ------------------------------------------------------------------ retrieval over units
    @property
    def n_rounds(self) -> int:
        return len(self.item["origins"])

    def retrieve(self, question: str) -> Retrieval:
        """Rank the units for a question and score every round (embeds the question: part of the timed path)."""
        ix, n = self.unit_ix, self.n_rounds
        bm = np.array(ix.bm25.scores(question))
        q = np.asarray(ix.embedder.embed_query(question), np.float32)
        cos = ix.emb @ (q / max(float(np.linalg.norm(q)), 1e-9))
        norm = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-9)
        fused = (norm(bm) + norm(cos)) / 2                      # the hybrid sum scaled to [0, 1] (order unchanged)
        order = [int(i) for i in np.argsort(-fused, kind="stable")]
        scores = fused[:n].copy()
        note_rounds: dict[int, list[int]] = {}
        round_bm = None
        for j, nt in enumerate(self.notes):
            rs = nt.rounds
            if not rs:                                         # stands for its session's best rounds for this question
                if round_bm is None:
                    round_bm = self.round_ix.bm25.scores(question)
                sess = next(s for s in self.sessions if s["sid"] == nt.sid)["oids"]
                rs = sorted(sorted(sess, key=lambda o: (-round_bm[o], o))[:NOTE_FALLBACK_ROUNDS])
            note_rounds[j] = rs
            for r in rs:
                scores[r] = max(scores[r], fused[n + j])
        return Retrieval(order, scores, note_rounds)

    def unit_rounds(self, ret: Retrieval, u: int) -> list[int]:
        """The rounds a unit stands for."""
        n = self.n_rounds
        return [u] if u < n else list(ret.note_rounds[u - n])

    def candidate_rounds(self, ret: Retrieval, limit: int) -> list[int]:
        """Ranked units expanded to rounds, deduplicated in rank order, the first `limit`."""
        out: list[int] = []
        seen: set[int] = set()
        for u in ret.unit_order:
            for r in self.unit_rounds(ret, u):
                if r not in seen:
                    seen.add(r)
                    out.append(r)
            if len(out) >= limit:
                break
        return out[:limit]

    def seed_rounds(self, ret: Retrieval, n_units: int) -> list[int]:
        """The rounds of the first `n_units` ranked units, deduplicated in rank order."""
        out: list[int] = []
        seen: set[int] = set()
        for u in ret.unit_order[:n_units]:
            for r in self.unit_rounds(ret, u):
                if r not in seen:
                    seen.add(r)
                    out.append(r)
        return out

    # ------------------------------------------------------------------ notes
    def notes_for(self, oids: list[int]) -> list[int]:
        """Indices of the notes of the sessions the rounds belong to, in note order."""
        sids = {self.item["origins"][o]["sid"] for o in oids}
        return [j for j, nt in enumerate(self.notes) if nt.sid in sids]

    def format_notes(self, note_ids: list[int]) -> str:
        """The notes block appended to the evidence ('' when there are none)."""
        if not note_ids:
            return ""
        return NOTES_HEADER + "\n" + "\n".join(f"- ({self.notes[j].sid}, {self.notes[j].date}) {self.notes[j].text}"
                                              for j in note_ids)

    # ------------------------------------------------------------------ skeleton (adapted from opmem.core.memory)
    def idf(self, key: str) -> float:
        """memory.py:271-272"""
        return math.log(1 + self.n_rounds / max(1, len(self.entity_index.get(key, ()))))

    def question_keys(self, question: str) -> list[str]:
        """memory.py:274-287 (question keys present in the entity index)."""
        cands = set(lexical_entities(question))
        for k in list(cands):
            cands |= alias_keys(k)
        words = normalize_key(question).split()
        for n in range(1, 5):
            for i in range(len(words) - n + 1):
                g = " ".join(words[i:i + n])
                if n == 1 and (g in QUESTION_STOP or g in SENT_START_STOP or len(g) < 3):
                    continue
                cands.add(g)
        return sorted(k for k in cands if k in self.entity_index)

    def expand(self, qkeys: list[str], seeds: list[int], fused: np.ndarray, hop_limit: int,
               fanout_cap: int = FANOUT_CAP) -> dict[int, int]:
        """memory.py:289-321: {round: hop distance}, seeds at hop 0; hop h adds at most `fanout_cap` new rounds,
        strongest link (summed idf of linking keys) first; seed-derived keys with posting lists longer than
        max(8, N/8) are not followed; the question's keys always are. No model call."""
        common = max(8, self.n_rounds // 8)
        cand = {o: 0 for o in seeds}
        expanded: set[str] = set()
        frontier = set(qkeys)
        for s in seeds:
            frontier |= {k for k in self.skeletons[s] if len(self.entity_index[k]) <= common}
        for hop in range(1, hop_limit + 1):
            strength: dict[int, float] = defaultdict(float)
            for k in frontier - expanded:
                post = self.entity_index.get(k)
                if not post:
                    continue
                w = self.idf(k)
                for o in post:
                    if o not in cand:
                        strength[o] += w
            expanded |= frontier
            new = sorted(strength, key=lambda o: (-strength[o], -fused[o], o))[:fanout_cap]
            for o in new:
                cand[o] = hop
            frontier = set()
            for o in new:
                frontier |= {k for k in self.skeletons[o] if len(self.entity_index[k]) <= common}
            if not new:
                break
        return cand

    def rank(self, cand: dict[int, int], fused: np.ndarray, qkeys: list[str]) -> list[int]:
        """memory.py:323-331 with the default weights (seed 1.0, entity 0.5, hop 0.1)."""
        w = RANK_WEIGHTS
        denom = sum(self.idf(k) for k in qkeys) or 1.0
        qset = set(qkeys)

        def score(o: int) -> float:
            ov = sum(self.idf(k) for k in qset.intersection(self.skeletons[o])) / denom if qkeys else 0.0
            return w["seed"] * float(fused[o]) + w["entity"] * ov - w["hop"] * cand[o]
        return sorted(cand, key=lambda o: (-score(o), o))

    def fuzzy_keys(self, entity: str) -> list[str]:
        """memory.py:333-344: index keys that match a free-text name."""
        mk = normalize_key(entity)
        if not mk:
            return []
        keys = {mk} | alias_keys(mk)
        mset = set(mk.split())
        for k in self.entity_index:
            kw = set(k.split())
            if len(k) >= 3 and (kw <= mset or mset <= kw):
                keys.add(k)
        keys |= set(difflib.get_close_matches(mk, list(self.entity_index), n=5, cutoff=0.85))
        return sorted(k for k in keys if k in self.entity_index)

    def linked_rounds(self, keys: list[str] | set[str], exclude, fused: np.ndarray, limit: int) -> list[int]:
        """Rounds in the posting lists of `keys` not in `exclude`, strongest first (summed idf of the linking keys,
        then `fused`, then id), at most `limit` (memory.py:419-424)."""
        strength: dict[int, float] = defaultdict(float)
        for k in keys:
            for o in self.entity_index.get(k, ()):
                if o not in exclude:
                    strength[o] += self.idf(k)
        return sorted(strength, key=lambda o: (-strength[o], -fused[o], o))[:limit]


def _vectors(texts: list[str], embedder: Embedder, doc_emb: Mapping[str, np.ndarray] | None) -> np.ndarray:
    """Document vectors for `texts`: from `doc_emb` (keyed by text_key) where present, else embedded."""
    have = doc_emb or {}
    todo = list(dict.fromkeys(t for t in texts if text_key(t) not in have))
    new: dict[str, np.ndarray] = {}
    if todo:
        for t, v in zip(todo, embedder.embed_docs(todo)):
            new[text_key(t)] = v
    if not texts:
        return np.zeros((0, 0), np.float32)
    return np.stack([np.asarray(have[text_key(t)] if text_key(t) in have else new[text_key(t)], np.float32)
                     for t in texts])
