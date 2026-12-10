import threading

from opmem import Memory
from opmem.embed import HashEmbedder
from opmem.llm import FakeChat

from .lib_helpers import fake_chat, fake_fn, history


def test_flush_waits_for_slow_model(tmp_path):
    chat = FakeChat(fake_fn, delay=0.05)
    m = Memory(path=str(tmp_path / "m.db"), model=chat, embedder=HashEmbedder())
    history(m, n=4)
    assert m.stats("alice")["pending"] + m.stats("alice")["processed"] == 4
    assert m.flush(30)
    assert m.stats("alice")["processed"] == 4 and len(chat.calls) == 4
    m.close()


def test_failure_marks_failed_and_falls_back_to_lexical(tmp_path):
    def boom(messages, max_tokens, role):
        raise ConnectionError("secret text should not be stored: Zorblax")
    m = Memory(path=str(tmp_path / "m.db"), model=FakeChat(boom), embedder=HashEmbedder())
    history(m, n=3)
    m.flush(30)
    assert m.stats("alice")["failed"] == 3 and m.stats("alice")["rounds"] == 3
    assert m.search("Zorblax code", "alice")                    # data kept, lexical retrieval still works
    m.close()
    raw = (tmp_path / "m.db").read_bytes()
    assert b"secret text should not be stored" not in raw and b"ConnectionError" in raw


def test_one_failure_does_not_stop_the_queue(tmp_path):
    n = {"c": 0}

    def flaky(messages, max_tokens, role):
        n["c"] += 1
        if n["c"] == 1:
            raise RuntimeError("x")
        return fake_fn(messages, max_tokens, role)
    m = Memory(path=str(tmp_path / "m.db"), model=FakeChat(flaky), embedder=HashEmbedder())
    history(m, n=3)
    m.flush(30)
    st = m.stats("alice")
    assert st["failed"] == 1 and st["processed"] == 2
    m.close()


def test_append_during_processing_is_reprocessed(tmp_path):
    gate = threading.Event()
    started = threading.Event()

    def slow(messages, max_tokens, role):
        started.set()
        gate.wait(10)
        return fake_fn(messages, max_tokens, role)
    m = Memory(path=str(tmp_path / "m.db"), model=FakeChat(slow), embedder=HashEmbedder())
    m.add("first Zorblax round", "u", session_id="s", timestamp="2024-01-01T00:00:00")
    assert started.wait(10)
    m.add("second Quantaro round", "u", session_id="s")          # session changes while its record is being written
    gate.set()
    assert m.flush(30)
    assert m.stats("u")["processed"] == 1 and m.stats("u")["pending"] == 0
    assert len(m.export("u")["sessions"][0]["rounds"]) == 2
    m.close()


def test_clean_shutdown(tmp_path):
    m = Memory(path=str(tmp_path / "m.db"), model=fake_chat(), embedder=HashEmbedder())
    history(m)
    m.close()
    m.close()
    assert not m._worker._thread.is_alive()
    with Memory(path=str(tmp_path / "m.db"), embedder=HashEmbedder()) as again:
        assert again.stats()["processed"] == 6


def test_failed_sessions_are_retried_on_open_with_cap_and_by_retry_failed(tmp_path):
    p = str(tmp_path / "m.db")
    calls = {"n": 0}

    def down(messages, max_tokens, role):
        calls["n"] += 1
        raise ConnectionError("down")
    m = Memory(path=p, model=FakeChat(down), embedder=HashEmbedder())
    history(m, n=2)
    m.flush(30)
    st = m.stats("alice")
    assert st["failed"] == 2 and st["errors"] == {"ConnectionError": 2}
    m.close()
    for _ in range(2):                                           # attempts 2 and 3 happen on reopen
        m = Memory(path=p, model=FakeChat(down), embedder=HashEmbedder())
        m.flush(30)
        m.close()
    sess = Memory(path=p, model=fake_chat(), embedder=HashEmbedder())
    sess.flush(30)
    assert sess.stats("alice")["failed"] == 2                    # cap of 3 reached: not retried on open
    assert sess.retry_failed("alice") == 2
    assert sess.flush(30)
    assert sess.stats("alice")["processed"] == 2 and sess.stats("alice")["errors"] == {}
    assert sess.retry_failed() == 0
    sess.close()


def test_failed_sessions_not_retried_without_model(tmp_path):
    p = str(tmp_path / "m.db")

    def down(messages, max_tokens, role):
        raise ConnectionError("down")
    m = Memory(path=p, model=FakeChat(down), embedder=HashEmbedder())
    history(m, n=1)
    m.flush(30)
    m.close()
    m = Memory(path=p, embedder=HashEmbedder())
    m.flush(30)
    assert m.stats("alice")["failed"] == 1
    m.close()
