"""Embedders for the product code path.

`FastEmbedder` runs BAAI/bge-small-en-v1.5 through fastembed on CPU, the pilot's embedding model. As in the pilot,
documents are truncated to 2000 characters and queries carry the bge retrieval instruction, prepended explicitly.
Document vectors are cached in memory by the sha1 of the text; the cache can be saved to and loaded from an .npz file
so write-time embeddings are computed once and reused across systems and runs. `HashEmbedder` is a deterministic,
model-free stand-in for tests.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import threading
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")      # ONNX Runtime telemetry is on by default; before any import of it

MODEL = "BAAI/bge-small-en-v1.5"
DIM = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge-v1.5 retrieval instruction
DOC_CHARS = 2000


def default_cache_dir() -> str:
    """Where fastembed keeps its model files: $FASTEMBED_CACHE_PATH if set, else a stable per-user directory
    (LOCALAPPDATA/opmem/fastembed on Windows, ~/.cache/opmem/fastembed elsewhere), never the temp directory."""
    env = os.environ.get("FASTEMBED_CACHE_PATH")
    if env:
        return env
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return str(Path(base) / "opmem" / "fastembed")
    return str(Path.home() / ".cache" / "opmem" / "fastembed")


def text_key(text: str) -> str:
    """Cache key of a document text (sha1 of its UTF-8 bytes, as in the pilot)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _unit(m: np.ndarray) -> np.ndarray:
    return (m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)).astype(np.float32)


@runtime_checkable
class Embedder(Protocol):
    """Anything that embeds documents and queries into L2-normalized float32 vectors of one dimension."""

    def embed_docs(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class _DocCache:
    """Thread-safe vector cache keyed by text hash, with .npz persistence."""

    def __init__(self) -> None:
        self.vec: dict[str, np.ndarray] = {}
        self.lock = threading.Lock()

    def save(self, path: str | Path) -> None:
        with self.lock:
            keys = list(self.vec)
            mat = np.stack([self.vec[k] for k in keys]) if keys else np.zeros((0, DIM), np.float32)
        np.savez(path, keys=np.array(keys, dtype=str), vecs=mat)

    def load(self, path: str | Path) -> int:
        """Merge a saved cache into this one; returns the number of vectors read."""
        with np.load(path, allow_pickle=False) as z:
            keys, vecs = [str(k) for k in z["keys"]], z["vecs"]
        with self.lock:
            for k, v in zip(keys, vecs):
                self.vec[k] = np.asarray(v, np.float32)
        return len(keys)


class FastEmbedder:
    """bge-small-en-v1.5 on CPU through fastembed; the model is built on first use."""

    def __init__(self, model_name: str = MODEL, cache_dir: str | None = None, batch_size: int = 64,
                 cache: bool = True) -> None:
        """`cache=False` keeps no document vectors in memory (a long-lived library process stores them in SQLite)."""
        self.model_name, self.cache_dir, self.batch_size, self.cache = model_name, cache_dir, batch_size, cache
        self.dim = DIM if model_name == MODEL else None
        self._model = None
        self._cache = _DocCache()
        self._model_lock = threading.Lock()
        self._encode_lock = threading.Lock()

    def _get_model(self):
        with self._model_lock:
            if self._model is None:
                os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
                import onnxruntime
                if hasattr(onnxruntime, "disable_telemetry_events"):
                    onnxruntime.disable_telemetry_events()
                from fastembed import TextEmbedding
                self._model = TextEmbedding(self.model_name, cache_dir=self.cache_dir or default_cache_dir())
            return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        with self._encode_lock:     # one encode at a time; callers may be threads
            vs = list(model.embed(texts, batch_size=self.batch_size))
        return _unit(np.asarray(vs, np.float32))

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, DIM), np.float32)
        if not self.cache:
            return _unit(self._encode([t[:DOC_CHARS] for t in texts]))
        todo = list(dict.fromkeys(t for t in texts if text_key(t) not in self._cache.vec))
        if todo:
            vs = self._encode([t[:DOC_CHARS] for t in todo])
            with self._cache.lock:
                for t, v in zip(todo, vs):
                    self._cache.vec[text_key(t)] = v
        return _unit(np.stack([self._cache.vec[text_key(t)] for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([QUERY_PREFIX + text])[0]

    def save(self, path: str | Path) -> None:
        """Write the document-vector cache to an .npz file."""
        self._cache.save(path)

    def load(self, path: str | Path) -> int:
        """Merge a document-vector cache saved earlier; returns the number of vectors read."""
        return self._cache.load(path)


class HashEmbedder:
    """Deterministic test embedder: hashed bag of words in 384 dimensions, L2-normalized. No model, no network."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, np.float32)
        for w in re.findall(r"\w+", text.lower()):
            v[int.from_bytes(hashlib.sha1(w.encode()).digest()[:4], "little") % self.dim] += 1.0
        if not v.any():
            v[0] = 1.0
        return _unit(v)

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.stack([self._vec(t[:DOC_CHARS]) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)
