import threading

import pytest

from opmem.store import Store, lme_date, utc_iso


def test_dates():
    assert utc_iso("2024-03-05T10:00:00") == "2024-03-05T10:00:00+00:00"
    assert utc_iso("2024-03-05T10:00:00+02:00") == "2024-03-05T08:00:00+00:00"
    assert lme_date("2024-03-05T10:07:00+00:00") == "2024/03/05 (Tue) 10:07"
    with pytest.raises(ValueError):
        utc_iso("not a date")
    with pytest.raises(TypeError):
        utc_iso(5)


def test_paths_and_schema(tmp_path):
    p = tmp_path / "dir with spaces" / "sub dir" / "m.db"
    s = Store(p)
    assert p.exists()
    assert s._db.execute("PRAGMA secure_delete").fetchone()[0] in (1, 2)
    s.close()
    Store(p).close()                                   # reopen: schema is idempotent


def test_home_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    s = Store("~/.opmem/x.db")
    assert str(s.path).startswith(str(tmp_path))
    s.close()


def test_add_order_and_append(tmp_path):
    s = Store(tmp_path / "a.db")
    s.add_rounds("u", "late", ["l1"], "2024-02-01T00:00:00+00:00", {})
    ids = s.add_rounds("u", "early", ["e1", "e2"], "2024-01-01T00:00:00+00:00", {"k": 1})
    assert [r["text"] for r in s.user_rounds("u")] == ["e1", "e2", "l1"]
    more = s.add_rounds("u", "early", ["e3"], "2030-01-01T00:00:00+00:00", {})
    assert more[0] > ids[-1]
    rs = s.user_rounds("u")
    assert [r["text"] for r in rs] == ["e1", "e2", "e3", "l1"]
    assert rs[2]["timestamp"] == "2024-01-01T00:00:00+00:00"          # appended rounds inherit the session date
    assert s.user_sessions("u")[0]["metadata"] == {"k": 1}
    s.close()


def test_users_are_separate_and_session_ids_namespaced(tmp_path):
    s = Store(tmp_path / "a.db")
    s.add_rounds("u1", "s", ["one"], "2024-01-01T00:00:00+00:00", {})
    s.add_rounds("u2", "s", ["two"], "2024-01-01T00:00:00+00:00", {})
    assert [r["text"] for r in s.user_rounds("u1")] == ["one"]
    assert [r["text"] for r in s.user_rounds("u2")] == ["two"]
    s.close()


def test_keyword_search_scopes_to_user(tmp_path):
    s = Store(tmp_path / "a.db")
    a = s.add_rounds("u1", "s", ["the zorblax is blue", "bread"], "2024-01-01T00:00:00+00:00", {})
    s.add_rounds("u2", "s", ["zorblax elsewhere"], "2024-01-01T00:00:00+00:00", {})
    hits = s.keyword_search("u1", 'zorblax "quoted" -x', 5)
    assert [h["id"] for h in hits] == [a[0]]
    assert s.keyword_search("u1", "!!!", 5) == []
    s.close()


def test_stale_record_is_refused(tmp_path):
    s = Store(tmp_path / "a.db")
    s.add_rounds("u", "s", ["a"], "2024-01-01T00:00:00+00:00", {})
    assert s.save_record("u", "s", "wrong-key", "v", [], {}) is False
    assert s.stats("u")["pending"] == 1
    s.close()


def test_embedding_for_deleted_text_is_dropped(tmp_path):
    import numpy as np
    from opmem.embed import text_key
    s = Store(tmp_path / "a.db")
    s.put_embeddings("m", {text_key("ghost"): np.ones(4, np.float32)})
    assert s.get_embeddings("m", [text_key("ghost")]) == {}
    s.close()


def test_threads(tmp_path):
    s = Store(tmp_path / "a.db")
    errs = []

    def work(i):
        try:
            for j in range(20):
                s.add_rounds(f"u{i}", f"s{j}", [f"text {i} {j}"], "2024-01-01T00:00:00+00:00", {})
                s.user_rounds(f"u{i}")
        except Exception as e:                           # pragma: no cover
            errs.append(e)
    ts = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and s.stats()["rounds"] == 120
    s.close()


def test_failed_transaction_rolls_back(tmp_path):
    s = Store(tmp_path / "a.db")
    with pytest.raises(RuntimeError):
        with s.tx() as db:
            db.execute("INSERT INTO sessions (user_id, session_id, timestamp) VALUES ('u','s','t')")
            raise RuntimeError("boom")
    assert s.stats()["sessions"] == 0
    s.close()


def test_embedding_gc_is_indexed_and_cheap(tmp_path):
    import time
    import numpy as np
    from opmem.embed import text_key
    s = Store(tmp_path / "big.db")
    names = {r[1] for t in ("rounds", "notes") for r in s._db.execute(f"PRAGMA index_list({t})")}
    assert {"rounds_hash", "notes_hash"} <= names
    plan = " ".join(str(tuple(r)) for r in s._db.execute(
        "EXPLAIN QUERY PLAN DELETE FROM embeddings WHERE text_hash=? AND NOT EXISTS (SELECT 1 FROM rounds WHERE "
        "text_hash=?) AND NOT EXISTS (SELECT 1 FROM notes WHERE text_hash=?)", ("a", "a", "a")))
    assert "SCAN rounds" not in plan and "SCAN notes" not in plan and "rounds_hash" in plan and "notes_hash" in plan
    with s.tx() as db:                                              # 20k rounds with embeddings
        for i in range(20000):
            t = f"round {i}"
            cur = db.execute("INSERT INTO rounds (user_id, session_id, local_index, text, text_hash, timestamp) "
                             "VALUES ('u', ?, ?, ?, ?, 't')", (f"s{i // 50}", i % 50, t, text_key(t)))
            db.execute("INSERT INTO embeddings VALUES (?, 'm', 2, ?)", (text_key(t), np.ones(2, np.float32).tobytes()))
        for j in range(400):
            db.execute("INSERT INTO sessions (user_id, session_id, timestamp) VALUES ('u', ?, 't')", (f"s{j}",))
    t0 = time.perf_counter()
    for k in range(30):
        s.add_rounds("u", "s5", [f"appended {k}"], "t", {})        # append: reset + targeted GC
    assert (time.perf_counter() - t0) / 30 < 0.2
    s.close()


def test_indexes_added_to_existing_files(tmp_path):
    import sqlite3
    p = tmp_path / "old.db"
    s = Store(p)
    s._db.execute("DROP INDEX rounds_hash")
    s._db.execute("DROP INDEX notes_hash")
    s.close()
    s = Store(p)
    assert {r[1] for r in s._db.execute("PRAGMA index_list(rounds)")} >= {"rounds_hash"}
    s.close()
