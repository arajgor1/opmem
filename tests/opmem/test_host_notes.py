"""Host-written notes (change 5): `Memory.add(notes=, names=)`, the `source` column and its migration,
search_notes, ask on host-written sessions, forget semantics, appends."""
import json
import sqlite3

import pytest

from opmem import Memory
from opmem.embed import HashEmbedder, text_key
from opmem.llm import FakeChat
from opmem.memory import clean_host_notes
from opmem.store import HOST_PROMPT_VERSION, Store

from .lib_helpers import fake_fn


def counting_chat():
    """A model that records which roles were called; answers like lib_helpers.fake_fn."""
    return FakeChat(fake_fn)


def roles(chat):
    return [c[2] for c in chat.calls]


def mem(tmp_path, model=None, name="h.db"):
    return Memory(path=str(tmp_path / name), model=model, embedder=HashEmbedder())


TEXT = "I adopted a dog named Biscuit from the Maple Shelter on March 3rd. Biscuit is a beagle."


def test_validation():
    assert clean_host_notes(None, None) == ([], [])
    assert clean_host_notes(["  a  b\n c  ", "", "   ", "a  b c"], [" Maple\tShelter "]) == (["a b c"], ["Maple Shelter"])
    n, _ = clean_host_notes(["x" * 500], [])
    assert len(n[0]) == 300
    assert clean_host_notes(["n"] * 8, ["m"] * 25)[0] == ["n"]                     # eight allowed (repeats collapse)
    for bad in (["n"] * 9,):
        with pytest.raises(ValueError, match="at most 8"):
            clean_host_notes(bad, [])
    with pytest.raises(ValueError, match="at most 25"):
        clean_host_notes([], [f"n{i}" for i in range(26)])
    for bad in ("not a list", [1], [None], {"a": 1}):
        with pytest.raises(ValueError):
            clean_host_notes(bad, [])
        with pytest.raises(ValueError):
            clean_host_notes([], bad)


def test_bad_arguments_store_nothing(tmp_path):
    with mem(tmp_path) as m:
        with pytest.raises(ValueError):
            m.add(TEXT, session_id="s", notes=["n"] * 9)
        with pytest.raises(ValueError):
            m.add(TEXT, session_id="s", names=[str(i) for i in range(26)])
        assert m.stats()["sessions"] == 0
        assert m.add("   ", notes=["a note"]) == []                                 # nothing to store, no session


def test_remember_with_notes_is_processed_at_once_and_never_calls_the_write_model(tmp_path):
    chat = counting_chat()
    with mem(tmp_path, model=chat) as m:
        m.add(TEXT, session_id="s1", timestamp="2024-03-04T10:00:00",
              notes=["The user adopted a beagle named Biscuit on 2024-03-03.", "Adopted from the Maple Shelter."],
              names=["Biscuit", "Maple Shelter", "March 3rd"])
        st = m.stats()                                  # no flush: the notes are searchable at once
        assert st["notes"] == 2 and st["notes_by_source"] == {"model": 0, "host": 2}
        assert st["pending"] == 0 and st["processed"] == 1 and st["failed"] == 0
        assert m.flush(30)
        e = m.export()["sessions"][0]
        assert e["status"] == "processed" and {n["source"] for n in e["notes"]} == {"host"}
        assert [n["text"] for n in e["notes"]] == ["The user adopted a beagle named Biscuit on 2024-03-03.",
                                                     "Adopted from the Maple Shelter."]
        assert {s["name"] for s in e["skeleton"]} == {"Biscuit", "Maple Shelter", "March 3rd"}
        assert "write" not in roles(chat)
        res = m.ask("What is the name of my dog?")
        assert res["design"] == "FAST-B" and res["config"] == "fast" and res["citations"]
        answer_calls = [c for c in chat.calls if c[2] == "answer"]
        assert answer_calls and "beagle named Biscuit" in answer_calls[0][0][1]["content"]   # the notes were shown
        assert "write" not in roles(chat)
    with mem(tmp_path, model=chat) as again:                    # reopened with a model: still no write call
        again.flush(30)
        assert "write" not in roles(chat) and again.stats()["notes_by_source"] == {"model": 0, "host": 2}


def test_notes_without_a_model_are_searchable(tmp_path):
    with mem(tmp_path) as m:
        m.add(TEXT, session_id="s1", timestamp="2024-03-04T10:00:00", notes=["The user adopted a beagle named Biscuit."])
        m.add("Plain talk about bread and weather.", session_id="s2", timestamp="2024-03-05T10:00:00")   # no notes
        m.flush(30)
        found = m.search_notes("beagle named Biscuit", limit=5)
        assert found[0] == {"text": "The user adopted a beagle named Biscuit.", "session": "s1",
                            "timestamp": "2024-03-04T10:00:00+00:00", "source": "host"}
        assert m.search_notes("beagle", limit=0) == []
        assert len(m.search_notes("beagle", limit=30)) == 1
        with pytest.raises(ValueError):
            m.search_notes("beagle", limit=-1)


def test_search_notes_empty_without_notes_or_for_a_lexical_store(tmp_path):
    with mem(tmp_path) as m:
        assert m.search_notes("anything") == []
        m.add("Just text.", session_id="a")
        m.flush(30)
        assert m.search_notes("text") == []                                  # no notes at all


def test_names_link_only_to_rounds_that_mention_them(tmp_path):
    with mem(tmp_path) as m:
        ids = m.add([{"role": "user", "content": "Alice lives in Lisbon."}, {"role": "assistant", "content": "ok"},
                     {"role": "user", "content": "Totally unrelated."}], session_id="s", names=["Lisbon", "Zanzibar!"])
        assert len(ids) == 2
        sk = {s["name"]: s["rounds"] for s in m.export()["sessions"][0]["skeleton"]}
        assert sk["Lisbon"] == [ids[0]]                                        # only the round that contains it
        assert sk["Zanzibar!"] == ids                                          # in no round: all rounds of the call
        assert m.stats()["notes"] == 0 and m.stats()["pending"] == 0           # names alone are a host record too


def test_appending_keeps_and_extends_host_notes(tmp_path):
    chat = counting_chat()
    with mem(tmp_path, model=chat) as m:
        i1 = m.add("First: Quillfeather talk.", session_id="s", timestamp="2024-01-01T00:00:00",
                   notes=["Note one", "Note two"], names=["Quillfeather"])
        i2 = m.add("Second: Marbleroot talk.", session_id="s", timestamp="2030-01-01T00:00:00",
                   notes=["Note two", "Note three"], names=["Marbleroot"])
        e = m.export()["sessions"][0]
        assert [n["text"] for n in e["notes"]] == ["Note one", "Note two", "Note three"]      # exact repeat skipped
        sk = {s["name"]: s["rounds"] for s in e["skeleton"]}
        assert sk == {"Quillfeather": i1, "Marbleroot": i2}
        i3 = m.add("Third round without notes.", session_id="s")             # appended without notes: record stays the host's
        e = m.export()["sessions"][0]
        assert e["status"] == "processed" and len(e["notes"]) == 3 and len(e["rounds"]) == 3 and i3
        m.flush(30)
        assert "write" not in roles(chat) and m.stats()["notes_by_source"]["host"] == 3
        assert m.search_notes("Note three")                                   # the model view is still served
        assert m.ask("q?")["design"] == "FAST-B"


def test_adding_notes_to_a_model_written_session_replaces_the_model_record(tmp_path):
    chat = counting_chat()
    with mem(tmp_path, model=chat) as m:
        m.add("Alpha beta Zorblaxer talk.", session_id="s", timestamp="2024-01-01T00:00:00")
        m.flush(30)
        assert m.stats()["notes_by_source"] == {"model": 1, "host": 0}
        m.add("More talk.", session_id="s", notes=["Host note"])
        assert m.stats()["notes_by_source"] == {"model": 0, "host": 1}         # the stale model notes went with the append
        m.flush(30)
        assert m.stats()["notes_by_source"] == {"model": 0, "host": 1}


def test_mixed_store_uses_the_model_view_and_a_notes_free_session_does_not_force_lexical(tmp_path):
    chat = counting_chat()
    with mem(tmp_path, model=chat) as m:
        m.add("Plain one.", session_id="plain", timestamp="2024-01-01T00:00:00")
        m.flush(30)
        m.add(TEXT, session_id="host", timestamp="2024-01-02T00:00:00", notes=["Biscuit is a beagle."])
        m.flush(30)
        assert m.stats()["notes_by_source"] == {"model": 1, "host": 1}        # the plain session has model notes
        assert m.ask("dog?")["design"] == "FAST-B"
    with mem(tmp_path, name="nomodel.db") as m2:                                 # no model at all
        m2.add("Plain one.", session_id="plain", timestamp="2024-01-01T00:00:00")
        m2.add(TEXT, session_id="host", timestamp="2024-01-02T00:00:00", notes=["Biscuit is a beagle."])
        m2.flush(30)
        corpus = m2._corpus("default", "dog?")
        assert corpus.records is not None and len(corpus.records) == 2          # the notes-free session joins the model view
        assert [n["source"] for n in m2.search_notes("beagle")] == ["host"]


def test_a_store_without_any_host_session_and_without_a_model_stays_lexical(tmp_path):
    with mem(tmp_path) as m:
        m.add("Plain one.", session_id="plain")
        m.flush(30)
        assert m._corpus("default", "q").records is None                        # alpha 1 behaviour unchanged


# ------------------------------------------------------------------ forget


def test_forget_session_removes_host_notes_vectors_and_fts_rows(tmp_path):
    db = tmp_path / "f.db"
    with Memory(path=str(db), embedder=HashEmbedder()) as m:
        m.add(TEXT, "u", session_id="gone", timestamp="2024-03-04T10:00:00",
              notes=["Secretnote Quillfeather-Zeppelin-4417 about Biscuit"], names=["Quillfeather-Zeppelin-4417"])
        m.add("Keep this session about Marbleroot.", "u", session_id="stay", notes=["Staynote Marbleroot"])
        m.flush(30)
        assert m.stats("u")["notes_by_source"]["host"] == 2
        assert m.forget("u", session_id="gone") == 1
        st = m.stats("u")
        assert st["notes_by_source"] == {"model": 0, "host": 1}
        assert all("Quillfeather" not in n["text"] for n in m.search_notes("Quillfeather", "u"))
    raw = b"".join(p.read_bytes() for s in ("", "-wal", "-shm", "-journal") if (p := type(db)(str(db) + s)).exists())
    emb = HashEmbedder()
    gone_note = "Secretnote Quillfeather-Zeppelin-4417 about Biscuit"
    for variant in (gone_note, gone_note.lower(), gone_note.upper(), "Quillfeather", "quillfeather", "QUILLFEATHER",
                    "Secretnote", "secretnote", TEXT, "Biscuit", "biscuit"):
        assert variant.encode() not in raw, variant
    assert emb.embed_docs([gone_note])[0].tobytes() not in raw
    assert emb.embed_docs([TEXT])[0].tobytes() not in raw
    assert b"Staynote" in raw and emb.embed_docs(["Staynote Marbleroot"])[0].tobytes() in raw


def test_forget_user_removes_host_notes_everywhere(tmp_path):
    with mem(tmp_path) as m:
        m.add(TEXT, "u", session_id="a", notes=["Hostnote one"], names=["Biscuit"])
        m.add(TEXT, "v", session_id="b", notes=["Hostnote two"])
        assert m.forget("u") == 1
        assert m.stats()["notes_by_source"]["host"] == 1 and m.stats("u")["notes"] == 0
        db = m.store._db
        assert db.execute("SELECT COUNT(*) FROM fts_notes").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM skeleton").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM embeddings WHERE text_hash=?", (text_key("Hostnote one"),)).fetchone()[0] == 0


def test_forget_one_round_keeps_host_notes_but_drops_name_links_to_it(tmp_path):
    with mem(tmp_path) as m:
        ids = m.add([{"role": "user", "content": "Alice lives in Lisbon."}, {"role": "assistant", "content": "ok"},
                     {"role": "user", "content": "Bob lives in Porto."}, {"role": "assistant", "content": "fine"}],
                    session_id="s", notes=["Alice in Lisbon; Bob in Porto"], names=["Lisbon", "Porto"])
        assert m.forget(memory_id=ids[0]) == 1
        m.flush(30)
        e = m.export()["sessions"][0]
        assert e["status"] == "processed" and [r["id"] for r in e["rounds"]] == [ids[1]]
        assert [n["text"] for n in e["notes"]] == ["Alice in Lisbon; Bob in Porto"]     # kept: the library cannot rewrite it
        sk = {s["name"]: s["rounds"] for s in e["skeleton"]}
        assert sk == {"Porto": [ids[1]]}                                                # the link to the deleted round is gone
        assert m._corpus("default", "q").records is not None                           # still served by the model view
        assert m.forget(memory_id=ids[1]) == 1                                         # last round: the notes go too
        assert m.stats()["notes"] == 0 and m.stats()["sessions"] == 0


# ------------------------------------------------------------------ storage: migration and source


def alpha1_db(path):
    """A database as alpha 1 wrote it: schema version 1, notes without `source`."""
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    INSERT INTO meta VALUES ('schema_version', '1');
    CREATE TABLE sessions (seq INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
      timestamp TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}', status TEXT NOT NULL DEFAULT 'pending', error TEXT,
      writetime_key TEXT, prompt_version TEXT, attempts INTEGER NOT NULL DEFAULT 0, UNIQUE (user_id, session_id));
    CREATE TABLE rounds (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
      local_index INTEGER NOT NULL, text TEXT NOT NULL, text_hash TEXT NOT NULL, timestamp TEXT NOT NULL,
      metadata TEXT NOT NULL DEFAULT '{}');
    CREATE TABLE notes (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
      text TEXT NOT NULL, text_hash TEXT NOT NULL, rounds TEXT NOT NULL);
    CREATE TABLE skeleton (user_id TEXT NOT NULL, round_id INTEGER NOT NULL, key TEXT NOT NULL);
    CREATE TABLE embeddings (text_hash TEXT NOT NULL, model TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL,
      PRIMARY KEY (text_hash, model));
    CREATE VIRTUAL TABLE fts_rounds USING fts5(text);
    CREATE VIRTUAL TABLE fts_notes USING fts5(text);
    INSERT INTO sessions (user_id, session_id, timestamp, status, prompt_version) VALUES
      ('u', 's', '2024-01-01T00:00:00+00:00', 'processed', 'write-v2');
    INSERT INTO rounds (user_id, session_id, local_index, text, text_hash, timestamp) VALUES
      ('u', 's', 0, 'old round', 'h1', '2024-01-01T00:00:00+00:00');
    INSERT INTO notes (user_id, session_id, text, text_hash, rounds) VALUES ('u', 's', 'old note', 'h2', '[1]');
    INSERT INTO fts_notes (rowid, text) VALUES (1, 'old note');
    """)
    con.commit()
    con.close()


def test_alpha1_database_is_migrated_in_place(tmp_path):
    p = tmp_path / "old.db"
    alpha1_db(str(p))
    s = Store(p)
    assert s.stats("u")["notes_by_source"] == {"model": 1, "host": 0}
    assert s.user_notes("u")[0]["source"] == "model" and s.user_notes("u")[0]["text"] == "old note"
    assert s._db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    s.close()
    Store(p).close()                                                           # idempotent
    with Memory(path=str(p), embedder=HashEmbedder()) as m:                    # and usable: a host session next to it
        m.add("new text", "u", session_id="n", notes=["fresh host note"])
        assert m.stats("u")["notes_by_source"] == {"model": 1, "host": 1}
        assert m.export("u")["sessions"][0]["notes"][0]["source"] == "model"


def test_a_newer_schema_is_refused(tmp_path):
    p = tmp_path / "new.db"
    Store(p).close()
    con = sqlite3.connect(p)
    con.execute("UPDATE meta SET value='99' WHERE key='schema_version'")
    con.commit()
    con.close()
    with pytest.raises(RuntimeError, match="schema version"):
        Store(p)


def test_host_record_is_keyed_to_the_content(tmp_path):
    with mem(tmp_path) as m:
        m.add("some text", "u", session_id="s", notes=["a note"])
        s = m.store.user_sessions("u")[0]
        assert (s["status"], s["prompt_version"]) == ("processed", HOST_PROMPT_VERSION)
        assert json.dumps(s["writetime_key"]) and len(s["writetime_key"]) == 64
        c = m._corpus("u", "q")
        assert c.records is not None and c.records[s["writetime_key"]]["notes"][0]["text"] == "a note"


def test_save_record_never_replaces_a_host_record(tmp_path):
    """The race: the worker started write_session on a pending session, then the host added notes (same content);
    the worker's late save_record must not overwrite the host record."""
    from opmem.store import lme_date
    from opmem.writetime import session_key
    s = Store(tmp_path / "r.db")
    s.add_rounds("u", "s", ["round one"], "2024-01-01T00:00:00+00:00", {})
    ts, rows = s.session_texts("u", "s")
    key = session_key(lme_date(ts), [t for _, t in rows])
    s.add_rounds("u", "s", [], "2024-01-01T00:00:00+00:00", {}, host={"notes": ["host note"], "names": [],
                                                                       "model": "m", "embeddings": {}})
    ts, rows = s.session_texts("u", "s")
    key2 = session_key(lme_date(ts), [t for _, t in rows])
    assert key2 == key                                           # same content, so the key check alone would pass
    assert s.save_record("u", "s", key, "write-v2", [{"text": "model note", "rounds": [1]}], {}) is False
    assert [n["text"] for n in s.user_notes("u")] == ["host note"]
    assert s.session_version("u", "s") == HOST_PROMPT_VERSION
    s.close()


def test_recall_builds_one_view_and_matches_search_plus_search_notes(tmp_path):
    with mem(tmp_path) as m:
        m.add(TEXT, session_id="s1", timestamp="2024-03-04T10:00:00", notes=["The user adopted a beagle named Biscuit."])
        m.add("Bread and weather talk.", session_id="s2", timestamp="2024-03-05T10:00:00", notes=["Likes bread."])
        m.flush(30)
        want = {"results": m.search("beagle Biscuit", limit=3), "notes": m.search_notes("beagle Biscuit", limit=4)}
        builds = []
        real = m._view
        m._view = lambda *a, **k: (builds.append(1), real(*a, **k))[1]
        assert m.recall("beagle Biscuit", limit=3, notes_limit=4) == want
        assert len(builds) == 1
        assert m.recall("beagle", notes_limit=0)["notes"] == []
        assert m.recall("beagle", mode="keyword")["results"] == m.search("beagle", mode="keyword")
        with pytest.raises(ValueError):
            m.recall("x", limit=0)
