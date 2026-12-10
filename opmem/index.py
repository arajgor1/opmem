"""Hybrid index over a list of text units (BM25 and dense cosine, OPA S2's hybrid rank) plus the page-fault lookup.

Ported from the pilot's opm/index.py (research code, 2026-11-10); the ranking math is unchanged. Differences: the
embedder is injected (opmem.embed.Embedder) instead of the pilot's sentence-transformers store, document embeddings may
be passed in precomputed, and any list of texts can be indexed ("units"); `ItemIndex.from_item` indexes an item's
origins as the pilot did.
"""
from __future__ import annotations

import re

import numpy as np

from .embed import Embedder
from .text import BM25, normalize_key


class ItemIndex:
    def __init__(self, texts: list[str], embedder: Embedder, doc_emb: np.ndarray | None = None) -> None:
        self.texts = list(texts)
        self.N = len(self.texts)
        self.bm25 = BM25(self.texts)
        self.embedder = embedder
        m = np.asarray(embedder.embed_docs(self.texts) if doc_emb is None else doc_emb, np.float32)
        if m.shape[0] != self.N:
            raise ValueError(f"doc_emb has {m.shape[0]} rows for {self.N} texts")
        self.emb = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        self.norm = [normalize_key(t) for t in self.texts]

    @classmethod
    def from_item(cls, item: dict, embedder: Embedder, doc_emb: np.ndarray | None = None) -> "ItemIndex":
        """Index an item's origins (the pilot's ItemIndex(item))."""
        return cls([o["text"] for o in item["origins"]], embedder, doc_emb)

    def hybrid(self, query: str) -> list[int]:
        """Units ranked by min-max normalized BM25 + cosine (OPA S2's hybrid_rank)."""
        bm = np.array(self.bm25.scores(query))
        q = np.asarray(self.embedder.embed_query(query), np.float32)
        cos = self.emb @ (q / max(float(np.linalg.norm(q)), 1e-9))
        norm = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-9)
        return [int(i) for i in np.argsort(-(norm(bm) + norm(cos)), kind="stable")]

    def lookup(self, phrase: str, question: str, exclude=(), top: int = 3) -> list[int]:
        """Page-fault lookup: units whose text mentions the phrase as whole words (normalized); if none, the
        content words of the phrase must all appear. Ranked by BM25(phrase + question), most recent first on ties."""
        k = normalize_key(phrase)
        if not k:
            return []
        word = lambda w: re.compile(r"(?<!\w)" + re.escape(w) + r"(?:s|es)?(?!\w)")    # whole word, plural allowed
        rx = word(k)
        hits = [o for o in range(self.N) if o not in exclude and rx.search(self.norm[o])]
        words = [w for w in k.split() if len(w) > 3]
        if not hits and len(words) >= 2:                    # multi-word phrase: all its content words, any order
            rxs = [word(w) for w in words]
            hits = [o for o in range(self.N) if o not in exclude and all(r.search(self.norm[o]) for r in rxs)]
        q = phrase + " " + question
        return sorted(hits, key=lambda o: (-self.bm25.score(q, o), -o))[:top]
