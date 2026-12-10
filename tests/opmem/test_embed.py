import os

import numpy as np
import pytest

from opmem.embed import DOC_CHARS, QUERY_PREFIX, Embedder, FastEmbedder, HashEmbedder, text_key


def test_hash_embedder():
    e = HashEmbedder()
    assert isinstance(e, Embedder)
    d = e.embed_docs(["red apple", "blue sky", ""])
    assert d.shape == (3, 384) and d.dtype == np.float32
    assert np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-5)
    assert np.array_equal(d, HashEmbedder().embed_docs(["red apple", "blue sky", ""]))
    q = e.embed_query("apple")
    assert q.shape == (384,) and d[0] @ q > d[1] @ q
    assert e.embed_docs([]).shape == (0, 384)


class FakeModel:
    def __init__(self):
        self.seen = []

    def embed(self, texts, batch_size=64):
        self.seen.append(list(texts))
        for t in texts:
            v = np.zeros(384, np.float32)
            v[len(t) % 384] = 3.0                     # deliberately not normalized
            yield v


def test_fastembedder_cache_prefix_truncation_and_npz(tmp_path):
    fe = FastEmbedder()
    assert fe._model is None                           # lazy
    fe._model = FakeModel()
    a = fe.embed_docs(["abc", "abc", "x" * 5000])
    assert fe._model.seen == [["abc", "x" * DOC_CHARS]]    # deduped and truncated to 2000 chars
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
    fe.embed_docs(["abc"])
    assert len(fe._model.seen) == 1                    # cache hit, no new encode
    fe.embed_query("what?")
    assert fe._model.seen[-1] == [QUERY_PREFIX + "what?"]
    p = tmp_path / "emb.npz"
    fe.save(p)
    fe2 = FastEmbedder()
    fe2._model = FakeModel()
    assert fe2.load(p) == 2
    b = fe2.embed_docs(["abc", "x" * 5000])
    assert fe2._model.seen == [] and np.allclose(b, a[[0, 2]])
    assert text_key("abc") == "a9993e364706816aba3e25717850c26c9cd0d89d"


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("OPM_SLOW") != "1", reason="downloads bge-small; set OPM_SLOW=1")
def test_fastembedder_real_model():
    fe = FastEmbedder()
    d = fe.embed_docs(["I adopted a dog named Rex.", "The stock market fell."])
    q = fe.embed_query("What is my dog called?")
    assert d.shape == (2, 384) and d[0] @ q > d[1] @ q


def test_default_cache_dir_resolution(monkeypatch, tmp_path):
    import sys
    from pathlib import Path
    from opmem.embed import default_cache_dir
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "env"))
    assert default_cache_dir() == str(tmp_path / "env")
    monkeypatch.delenv("FASTEMBED_CACHE_PATH")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "lad"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    d = Path(default_cache_dir())
    assert d == (tmp_path / "lad" / "opmem" / "fastembed" if sys.platform == "win32"
                 else tmp_path / "home" / ".cache" / "opmem" / "fastembed")
    import tempfile
    assert not str(d).startswith(tempfile.gettempdir()) or str(tmp_path).startswith(tempfile.gettempdir())


def test_fast_embedder_passes_the_cache_dir(monkeypatch, tmp_path):
    import sys
    import types
    seen = {}

    class FakeTE:
        def __init__(self, name, **kw):
            seen.update(kw)
    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=FakeTE))
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "img"))
    FastEmbedder()._get_model()
    assert seen["cache_dir"] == str(tmp_path / "img")
    FastEmbedder(cache_dir=str(tmp_path / "x"))._get_model()
    assert seen["cache_dir"] == str(tmp_path / "x")


def test_importing_opmem_disables_onnxruntime_telemetry():
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[2])
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    code = f"import sys; sys.path.insert(0, {root!r}); import os; assert 'ORT_DISABLE_TELEMETRY' not in os.environ; " \
           "import opmem; print(os.environ['ORT_DISABLE_TELEMETRY'])"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "1"


def test_building_the_model_calls_disable_telemetry_events(monkeypatch):
    import sys
    import types
    calls = []
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(disable_telemetry_events=lambda: calls.append(1)))
    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=lambda name, **kw: object()))
    FastEmbedder()._get_model()
    assert calls == [1]
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace())          # an older runtime without the call
    FastEmbedder()._get_model()
