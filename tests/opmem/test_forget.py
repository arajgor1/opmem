from pathlib import Path

from opmem import Memory
from opmem.embed import HashEmbedder

from .lib_helpers import SECRET_A, SECRET_B, fake_chat, fake_fn


def raw_bytes(db: Path) -> bytes:
    out = b""
    for suffix in ("", "-wal", "-shm", "-journal"):
        p = Path(str(db) + suffix)
        if p.exists():
            out += p.read_bytes()
    return out


def forgotten_texts(m, user, session_id=None):
    """Round and note texts (as stored) of what is about to be forgotten."""
    out = []
    for s in m.export(user)["sessions"]:
        if session_id is None or s["session_id"] == session_id:
            out += [r["text"] for r in s["rounds"]] + [n["text"] for n in s["notes"]]
    return out


def assert_gone(raw, texts, needles=()):
    """No text, lower-cased text, distinctive token (any case) or embedding vector of `texts` is in the bytes."""
    emb = HashEmbedder()
    assert texts
    for t in texts:
        for variant in (t, t.lower(), t.upper()):
            assert variant.encode() not in raw, variant
        assert emb.embed_docs([t])[0].tobytes() not in raw, t
    for n in needles:
        for variant in (n, n.lower(), n.upper()):
            assert variant.encode() not in raw, variant


def note_fn(messages, max_tokens, role):
    """Notes and skeleton that repeat the distinctive tokens of the session text (worst case for leaks)."""
    if role == "write":
        import json
        user = messages[-1]["content"]
        tok = next((w.strip(".,;:") for w in user.split() if "-" in w and w[0].isupper()), "Generic")
        return json.dumps({"skeleton": [{"name": tok, "rounds": [1]}], "notes": [{"text": f"User code {tok}", "rounds": [1]}]})
    return fake_fn(messages, max_tokens, role)


def build(tmp_path):
    from opmem.llm import FakeChat
    db = tmp_path / "f.db"
    m = Memory(path=str(db), model=FakeChat(note_fn), embedder=HashEmbedder())
    m.add(f"My vault code is {SECRET_A} and my cat Mittens naps.", "alice", session_id="a1", timestamp="2024-01-01T00:00:00")
    m.add(f"Other session text about bread.", "alice", session_id="a2", timestamp="2024-01-02T00:00:00")
    m.add(f"Bob stores {SECRET_B} in his notes.", "bob", session_id="b1", timestamp="2024-01-01T00:00:00")
    m.flush(30)
    return m, db


def test_forget_session_leaves_no_trace(tmp_path):
    m, db = build(tmp_path)
    assert SECRET_A.encode() in raw_bytes(db)                     # it was stored (sanity)
    gone = forgotten_texts(m, "alice", "a1")
    assert len(gone) == 2                                           # the round and its note
    assert m.forget("alice", session_id="a1") == 1
    m.close()
    raw = raw_bytes(db)
    assert_gone(raw, gone, (SECRET_A, "Quillfeather", "Zeppelin", "Mittens", "vault code"))
    assert SECRET_B.encode() in raw and b"bread" in raw             # other data remains


def test_forget_user_leaves_no_trace_and_keeps_others(tmp_path):
    m, db = build(tmp_path)
    gone = forgotten_texts(m, "alice")
    assert m.forget("alice") == 2
    assert m.export("alice")["sessions"] == [] and m.stats("alice")["rounds"] == 0
    m.close()
    raw = raw_bytes(db)
    assert_gone(raw, gone, (SECRET_A, "Mittens", "bread", "alice"))
    assert SECRET_B.encode() in raw


def test_forget_one_round_resets_session_and_scrubs_notes(tmp_path):
    db = tmp_path / "r.db"
    from opmem.llm import FakeChat
    m = Memory(path=str(db), model=FakeChat(note_fn), embedder=HashEmbedder())
    ids = m.add([{"role": "user", "content": f"Code {SECRET_A}"}, {"role": "assistant", "content": "ok"},
                 {"role": "user", "content": f"Keep Zanzibar please"}], "u", session_id="s", timestamp="2024-01-01T00:00:00")
    m.flush(30)
    assert len(ids) == 2
    gone = [r["text"] for r in m.export("u")["sessions"][0]["rounds"][:1]] + [n["text"] for n in m.export("u")["sessions"][0]["notes"]]
    assert m.forget("u", memory_id=ids[0]) == 1
    m.flush(30)                                                  # the survivor is re-processed without the deleted text
    e = m.export("u")["sessions"][0]
    assert [r["id"] for r in e["rounds"]] == [ids[1]]
    assert all(SECRET_A not in n["text"] for n in e["notes"])
    assert SECRET_A not in str(e["skeleton"])
    assert m.search(SECRET_A, "u", mode="keyword") == []
    assert m.search("Zanzibar", "u", mode="keyword")[0]["source_id"] == ids[1]
    m.close()
    raw = raw_bytes(db)
    assert_gone(raw, gone, (SECRET_A,))
    assert b"Zanzibar" in raw


def test_forget_wrong_user_or_unknown_ids_deletes_nothing(tmp_path):
    m, db = build(tmp_path)
    rid = m.export("alice")["sessions"][0]["rounds"][0]["id"]
    assert m.forget("bob", memory_id=rid) == 0
    assert m.forget("alice", session_id="nope") == 0
    assert m.forget("alice", memory_id=10_000) == 0
    assert m.stats("alice")["rounds"] == 2
    m.close()


def test_embeddings_only_removed_when_unreferenced(tmp_path):
    db = tmp_path / "e.db"
    m = Memory(path=str(db), embedder=HashEmbedder())
    m.add("shared sentence", "u1", session_id="s", timestamp="2024-01-01T00:00:00")
    m.add("shared sentence", "u2", session_id="s", timestamp="2024-01-01T00:00:00")
    m.flush()
    n = lambda: m.store._db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    assert n() == 1
    m.forget("u1")
    assert n() == 1                                              # u2 still uses it
    m.forget("u2")
    assert n() == 0
    m.close()


def test_append_flush_append_flush_forget_leaves_no_embedding(tmp_path):
    from opmem.llm import FakeChat
    db = tmp_path / "g.db"
    m = Memory(path=str(db), model=FakeChat(note_fn), embedder=HashEmbedder())
    texts = []
    m.add(f"First code {SECRET_A}", "u", session_id="s", timestamp="2024-01-01T00:00:00")
    m.flush(30)
    texts += forgotten_texts(m, "u")
    m.add(f"Second Quillfeather-Extra-1 line", "u", session_id="s")
    m.flush(30)
    n = m.store._db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    assert n == 2 + len(m.export("u")["sessions"][0]["notes"])      # old notes' vectors were collected on the append
    texts += forgotten_texts(m, "u")
    m.add(f"Third entry", "u", session_id="s")
    m.flush(30)
    texts += forgotten_texts(m, "u")
    assert m.forget("u") == 3
    assert m.store._db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0
    m.close()
    assert_gone(raw_bytes(db), texts, (SECRET_A,))


def test_forget_session_with_host_notes_leaves_no_trace(tmp_path):
    """Host-written notes, their vectors, FTS rows and name links go with the session (byte level)."""
    from opmem.llm import FakeChat
    db = tmp_path / "h.db"
    m = Memory(path=str(db), model=FakeChat(note_fn), embedder=HashEmbedder())
    m.add(f"My vault code is {SECRET_A} and my cat Mittens naps.", "alice", session_id="a1", timestamp="2024-01-01T00:00:00",
          notes=[f"Alice's vault holds {SECRET_A}", "Mittens the cat naps a lot"], names=["Mittens", SECRET_A])
    m.add(f"Bob stores {SECRET_B} in his notes.", "bob", session_id="b1", timestamp="2024-01-01T00:00:00",
          notes=[f"Bob keeps {SECRET_B}"])
    m.flush(30)
    gone = forgotten_texts(m, "alice", "a1")
    assert len(gone) == 3 and m.stats("alice")["notes_by_source"]["host"] == 2
    assert m.forget("alice", session_id="a1") == 1
    m.close()
    raw = raw_bytes(db)
    assert_gone(raw, gone, (SECRET_A, "Quillfeather", "Mittens", "vault"))
    assert SECRET_B.encode() in raw and b"Bob keeps" in raw
