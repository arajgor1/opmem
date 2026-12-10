import json
import os

import pytest

import opmem
from opmem import Memory, MissingApiKeyError, ModelRequiredError
from opmem.embed import HashEmbedder
from opmem.memory import messages_to_rounds

from .lib_helpers import SECRET_A, fake_chat, history


def mem(tmp_path, model=None, **kw):
    return Memory(path=str(tmp_path / "m.db"), model=model, embedder=HashEmbedder(), **kw)


def test_public_api():
    assert opmem.__version__ and opmem.Memory is Memory


def test_messages_grouped_like_the_loader():
    rs = messages_to_rounds([{"role": "user", "content": " hi "}, {"role": "assistant", "content": "hello"},
                             {"role": "assistant", "content": "alone"}, {"role": "user", "content": "q1"},
                             {"role": "user", "content": "q2"}])
    assert rs == ["User: hi\nAssistant: hello", "Assistant: alone", "User: q1", "User: q2"]
    assert messages_to_rounds("plain text") == ["plain text"]
    assert messages_to_rounds("  ") == []
    with pytest.raises(TypeError):
        messages_to_rounds([{"role": "user"}])
    with pytest.raises(TypeError):
        messages_to_rounds(5)


def test_round_trip_with_model(tmp_path):
    with mem(tmp_path, model=fake_chat()) as m:
        ids = history(m)
        assert m.flush(30)
        assert m.stats("alice") == {"sessions": 6, "pending": 0, "processed": 6, "failed": 0, "errors": {}, "rounds": 6,
                                    "notes": 6, "notes_by_source": {"model": 6, "host": 0}, "warnings": []}
        hits = m.search("Zorblax code", "alice", limit=3)
        assert hits[0]["quote"].startswith("User: I like gardening number 0") and SECRET_A in hits[0]["quote"]
        assert hits[0]["source_id"] == ids["s0"][0] and hits[0]["session_id"] == "s0"
        assert set(hits[0]) == {"quote", "source_id", "session_id", "session", "timestamp", "score"}
        res = m.ask("What is my Zorblax code?", "alice")
        assert res["answer"].startswith("A-") and res["mode"] == "fast" and res["design"] == "FAST-B"
        assert res["config"] == "fast" and m.ask("What is my Zorblax code?", "alice", mode="fast-max")["config"] == "fast-max"
        assert all(set(c) == {"quote", "source_id", "session", "timestamp"} for c in res["citations"])
        assert any(SECRET_A in c["quote"] for c in res["citations"])
        deep = m.ask("What is my Zorblax code?", "alice", mode="deep")
        assert deep["design"] == "OPM-R" and deep["citations"]
        e = m.export("alice")
        assert json.loads(json.dumps(e)) == e
        assert len(e["sessions"]) == 6 and e["sessions"][0]["notes"][0]["rounds"] == ids["s0"]
        assert e["sessions"][0]["skeleton"]
        assert m.export("nobody")["sessions"] == []


def test_no_model_end_to_end(tmp_path):
    with mem(tmp_path) as m:
        history(m)
        history(m, user="bob")
        m.flush()
        hits = m.search("Zorblax code", "alice")
        assert hits and SECRET_A in hits[0]["quote"] and len(hits) <= 10
        assert len(m.search("bread", "alice", limit=3)) == 3
        assert len(m.search("bread", "alice", limit=50)) == 6          # padded with retrieval rank, all rounds
        assert m.search("Zorblax", "alice", mode="keyword")[0]["source_id"] == hits[0]["source_id"]
        assert m.search("x", "stranger") == []
        with pytest.raises(ModelRequiredError, match="model"):
            m.ask("anything", "alice")
        assert m.forget("alice") == 6
        assert m.search("Zorblax code", "alice") == [] and m.search("Zorblax code", "bob")
    with pytest.raises(RuntimeError, match="closed"):
        m.add("x", "u")


def test_unprocessed_rounds_are_searchable_and_lexical(tmp_path):
    m = mem(tmp_path, model=fake_chat())
    m._worker._stop = True                      # nothing gets processed: the worker only skips jobs
    history(m)
    hits = m.search("Zorblax code", "alice")
    assert SECRET_A in hits[0]["quote"]
    assert m.stats("alice")["pending"] == 6
    assert m.ask("Zorblax?", "alice")["design"] == "FAST-B-lex"
    m._worker._stop = False
    m.close()


def test_search_validation(tmp_path):
    with mem(tmp_path) as m:
        with pytest.raises(ValueError):
            m.search("q", "u", mode="deep")
        with pytest.raises(ValueError):
            m.search("q", "u", limit=0)
        with pytest.raises(ValueError):
            m.ask("q", "u", mode="slow")


def test_ask_on_empty_user(tmp_path):
    with mem(tmp_path, model=fake_chat()) as m:
        r = m.ask("q?", "ghost")
        assert r["citations"] == [] and r["answer"]


def test_default_session_and_timestamp(tmp_path):
    with mem(tmp_path) as m:
        a = m.add("first", "u")
        b = m.add("second", "u")
        rows = m.export("u")["sessions"]
        assert len(rows) == 2 and rows[0]["session_id"] != rows[1]["session_id"] and a != b
        assert rows[0]["timestamp"].endswith("+00:00")
        assert m.add([], "u") == [] and m.add("", "u") == []


def test_api_key_read_at_call_time_and_never_stored(tmp_path, monkeypatch):
    import openai
    seen = {}

    class FakeClient:
        def __init__(self, **kw):
            seen["init_key"] = kw.get("api_key")
            self.chat = self

        completions = property(lambda self: self)

        def create(self, **kw):
            seen["call_key"] = kw.get("extra_headers", {}).get("Authorization", "")[len("Bearer "):] or None
            msg = type("M", (), {"content": "ok"})()
            ch = type("C", (), {"message": msg, "finish_reason": "stop"})()
            return type("R", (), {"choices": [ch], "usage": None})()
    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    monkeypatch.delenv("OPMEM_TEST_KEY", raising=False)
    secret = "sk-test-VERY-SECRET-123"
    with pytest.warns(UserWarning, match="api_key_env") as w:
        m = mem(tmp_path, model="some-model", base_url="http://localhost:1/v1", api_key_env="OPMEM_TEST_KEY")
    m.add("remember Zorblax", "u")
    m.flush()                                    # no key at construction: stored lexically, no model call, no attempt burned
    st = m.stats("u")
    assert st["processed"] == 1 and st["failed"] == 0 and "call_key" not in seen
    assert "OPMEM_TEST_KEY" not in st["warnings"][0] and "OPMEM_TEST_KEY" not in str(w[0].message)
    assert "disabled for this instance" in st["warnings"][0]
    assert m.search("Zorblax", "u")
    with pytest.raises(MissingApiKeyError, match="api_key_env"):
        m.ask("q", "u")
    monkeypatch.setenv("OPMEM_TEST_KEY", secret)
    m.chat.chat([{"role": "user", "content": "hi"}], 5)
    assert seen["call_key"] == secret and seen["init_key"] == "EMPTY"
    blob = repr(vars(m)) + repr(vars(m.chat)) + repr(vars(m.chat._inner))
    assert secret not in blob
    m.close()
    assert secret.encode() not in (tmp_path / "m.db").read_bytes()


def test_windows_path_with_spaces(tmp_path):
    p = tmp_path / "My Docs" / "mem ory.db"
    with Memory(path=str(p), embedder=HashEmbedder()) as m:
        m.add("hello world", "u")
    assert p.exists()
    with Memory(path=str(p), embedder=HashEmbedder()) as m2:                   # data survives reopening
        assert m2.search("hello", "u")[0]["quote"] == "hello world"


def test_pending_sessions_resume_on_reopen(tmp_path):
    p = str(tmp_path / "m.db")
    m = Memory(path=p, model=fake_chat(), embedder=HashEmbedder())
    m._worker._stop = True
    history(m)
    m.close()                                                  # stop flagged: nothing processed
    m2 = Memory(path=p, model=fake_chat(), embedder=HashEmbedder())
    assert m2.flush(30) and m2.stats("alice")["processed"] == 6
    m2.close()


def test_string_model_needs_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    with pytest.raises(ValueError, match="base_url"):
        Memory(path=str(tmp_path / "n.db"), model="gpt-x", embedder=HashEmbedder())
    with pytest.raises(ValueError, match="base_url"):
        Memory(path=str(tmp_path / "n.db"), model="gpt-x", base_url="", embedder=HashEmbedder())


def test_user_id_validation(tmp_path):
    with mem(tmp_path, model=fake_chat()) as m:
        for bad, exc in ((5, TypeError), (None, TypeError), ("", ValueError), ("  ", ValueError)):
            for call in (lambda: m.add("x", bad), lambda: m.search("q", bad), lambda: m.ask("q", bad),
                         lambda: m.export(bad)):
                with pytest.raises(exc):
                    call()
            if bad is not None:                                  # forget(None, ...) means the default user
                with pytest.raises(exc):
                    m.forget(bad, session_id="s")


def test_blank_message_rounds_are_kept():
    assert messages_to_rounds([{"role": "user", "content": ""}, {"role": "assistant", "content": " "}]) == \
        ["User: \nAssistant: "]


def test_default_embedder_keeps_no_document_cache(tmp_path):
    from opmem.embed import FastEmbedder
    import numpy as np
    with Memory(path=str(tmp_path / "e.db")) as m:                  # default embedder, model never loaded here
        assert isinstance(m.embedder, FastEmbedder) and m.embedder.cache is False
        m.embedder._encode = lambda texts: np.ones((len(texts), 384), np.float32)
        m.embedder.embed_docs(["a", "b"])
        assert m.embedder._cache.vec == {}
    fe = FastEmbedder()
    fe._encode = lambda texts: np.ones((len(texts), 384), np.float32)
    fe.embed_docs(["a"])
    assert len(fe._cache.vec) == 1                                   # the harness default still caches


def test_import_embeddings(tmp_path):
    import numpy as np
    from opmem.embed import text_key
    with mem(tmp_path) as m:
        m.add("known text", "u")
        m.flush()
        v = np.arange(384, dtype=np.float32)
        assert m.import_embeddings({text_key("known text"): v, text_key("never stored"): v}) == 1
        got = m.store.get_embeddings("HashEmbedder", [text_key("known text")])
        assert got[text_key("known text")].tolist() == v.tolist()            # replaced the worker's vector
        with pytest.raises(TypeError):
            m.stats(7)


def test_constructor_failure_closes_store(tmp_path, monkeypatch):
    import opmem.memory as memmod
    stores = []
    real = memmod.Store

    class Spy(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            stores.append(self)
    monkeypatch.setattr(memmod, "Store", Spy)
    monkeypatch.setattr(memmod, "OpenAIChat", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        Memory(path=str(tmp_path / "c.db"), model="m", base_url="http://x/v1", embedder=HashEmbedder())
    assert stores and stores[0]._db is None
    Memory(path=str(tmp_path / "c.db"), embedder=HashEmbedder()).close()     # the file is not left locked


def test_key_looking_api_key_env_is_never_echoed(tmp_path, monkeypatch):
    fake_key = "sk-ant-api03-ABCDEFG1234567890"           # a key pasted where the variable NAME belongs
    monkeypatch.delenv(fake_key, raising=False)
    seen = []
    with pytest.warns(UserWarning) as w:
        m = mem(tmp_path, model="x", base_url="http://localhost:1/v1", api_key_env=fake_key)
    seen += [str(x.message) for x in w]
    m.add("hello", "u")
    m.flush()
    with pytest.raises(MissingApiKeyError) as e:
        m.ask("q", "u")
    seen += [str(e.value), repr(m.stats("u"))]
    m.close()
    assert not any(fake_key in t for t in seen)


def test_stats_warning_follows_worker_state_not_env(tmp_path, monkeypatch):
    monkeypatch.delenv("OPMEM_W_KEY", raising=False)
    with pytest.warns(UserWarning):
        m = mem(tmp_path, model="x", base_url="http://localhost:1/v1", api_key_env="OPMEM_W_KEY")
    monkeypatch.setenv("OPMEM_W_KEY", "now-set")
    assert m.stats()["warnings"] and "reopen" in m.stats()["warnings"][0]       # still true: this instance has no notes
    m.close()
    m2 = mem(tmp_path, model="x", base_url="http://localhost:1/v1", api_key_env="OPMEM_W_KEY")
    assert m2.stats()["warnings"] == []
    m2.close()


def test_import_embeddings_checks_dimension(tmp_path):
    import numpy as np
    from opmem.embed import text_key
    with mem(tmp_path) as m:
        m.add("known text", "u")
        m.flush()
        with pytest.raises(ValueError, match="dimension 384"):
            m.import_embeddings({text_key("known text"): np.ones(10, np.float32)})
        with pytest.raises(ValueError, match="1-D"):
            m.import_embeddings({text_key("known text"): np.ones((2, 384), np.float32)})
        assert m.import_embeddings({text_key("known text"): np.ones(384, np.float32)}) == 1
        assert m.import_embeddings({}) == 0


def test_single_user_defaults_and_forget_guard(tmp_path):
    with mem(tmp_path) as m:
        a = m.add("my Zorblax lives here", session_id="s1")
        m.add("other bread note", session_id="s2")
        assert m.export()["user_id"] == "default" and len(m.export()["sessions"]) == 2
        hit = m.search("Zorblax")[0]
        assert hit["session"] == hit["session_id"] == "s1" and hit["source_id"] == a[0]
        with pytest.raises(ValueError, match="say which"):
            m.forget()
        assert m.stats()["rounds"] == 2
        assert m.forget(memory_id=a[0]) == 1                       # alone: the default user
        assert m.forget(session_id="s2") == 1
        m.add("again", "other")
        m.add("x")
        assert m.forget(user_id="default") == 1 and m.stats("other")["rounds"] == 1


def test_forget_never_reaches_another_users_data(tmp_path):
    with mem(tmp_path) as m:
        other = m.add("Zorblax of bob", user_id="bob", session_id="shared")
        m.add("Zorblax of default", session_id="shared")
        assert m.forget(memory_id=other[0]) == 0                   # bob's round id, default user
        assert m.forget(session_id="shared") == 1                  # only the default user's session
        assert m.stats("bob")["rounds"] == 1
        assert m.search("Zorblax", user_id="bob")[0]["source_id"] == other[0]


def test_ask_defaults_to_default_user(tmp_path):
    with mem(tmp_path, model=fake_chat()) as m:
        m.add("I own a Zorblax")
        m.flush()
        assert m.ask("What do I own?")["citations"]
