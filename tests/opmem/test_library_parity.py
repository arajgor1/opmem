"""Local stand-in for the S2 parity check: the library returns the same evidence ids and answers as calling
opmem.fast / opmem.deep directly on the pilot-format item and write-time records (FakeChat is deterministic)."""
import json
import re
from dataclasses import replace
from datetime import datetime, timezone

import pytest

import opmem.memory as memmod
from opmem import Memory, deep, fast
from opmem.embed import HashEmbedder
from opmem.index import ItemIndex
from opmem.itemview import ItemView, item_sessions
from opmem.llm import FakeChat
from opmem.store import lme_date, utc_iso
from opmem.trace import Trace
from opmem.writetime import process_sessions

from .lib_helpers import fake_fn

NOW = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
SESSIONS = [
    ("2024-01-01T09:00:00", ["I bought a Zorblax at the market.", "The Zorblax costs 40 dollars."]),
    ("2024-01-02T09:00:00", ["Weather in Lisbon is nice.", "Planning a Lisbon trip."]),
    ("2024-01-03T09:00:00", ["My cat Mittens sleeps a lot.", "Mittens ate fish."]),
    ("2024-01-04T09:00:00", ["I returned the Zorblax to Quentin Store.", "Quentin Store refunded 40 dollars."]),
] + [(f"2024-02-{i + 1:02d}T09:00:00", [f"Filler talk number {i} about gardening.", f"More chatter {i} about bread."])
     for i in range(6)]
QUESTION = "What Zorblax did I buy at the market?"
QDATE = lme_date(utc_iso(NOW))


def reading_fn(messages, max_tokens, role):
    """Like fake_fn, but a read pins the first 25 characters of the first excerpt it shows."""
    if role.startswith(("read", "fault_read")):
        user = messages[-1]["content"]
        m = re.search(r'<excerpt id="(\d+)"[^>]*>\n(.{25})', user, re.S)
        return json.dumps({"pins": [{"id": int(m.group(1)), "quote": m.group(2)}] if m else [], "lookups": [], "complete": False})
    return fake_fn(messages, max_tokens, role)


def pilot_item(question=QUESTION):
    origins = []
    for k, (ts, texts) in enumerate(SESSIONS):
        for t in texts:
            origins.append({"oid": len(origins), "sid": f"S{k + 1}", "date": lme_date(utc_iso(ts)), "text": t})
    return {"item_id": "alice", "bench": "longmemeval", "qtype": "", "question": question,
            "question_date": QDATE, "answer": "", "abstention": False, "origins": origins}


@pytest.fixture
def lib(tmp_path):
    def make(model=True, fn=reading_fn):
        m = Memory(path=str(tmp_path / "p.db"), model=FakeChat(fn) if model else None, embedder=HashEmbedder())
        for k, (ts, texts) in enumerate(SESSIONS):
            for t in texts:
                m.add(t, "alice", session_id=f"x{k}", timestamp=ts)
        m.flush(60)
        return m
    return make


def oids_of(m, citations):
    by_id = {r["id"]: i for i, r in enumerate(r for s in m.export("alice")["sessions"] for r in s["rounds"])}
    return sorted(by_id[c["source_id"]] for c in citations)


def records_for(item):
    sess = [(s["date"], s["texts"]) for s in item_sessions(item)]
    return process_sessions(FakeChat(fn=reading_fn), sess, max_concurrency=1)


def test_item_matches_pilot_format(lib):
    m = lib()
    c = m._corpus("alice", QUESTION, QDATE)
    assert c.item == pilot_item()
    assert c.records is not None
    m.close()


@pytest.mark.parametrize("design", ["FAST-B", "FAST-A"])
def test_fast_with_model_matches_direct_call(lib, monkeypatch, design):
    monkeypatch.setattr(memmod, "FAST_DESIGN", design)
    m = lib()
    item = pilot_item()
    if design == "FAST-A":                           # FAST-A refuses the alpha-2 answer changes
        m.fast_config = replace(m.fast_config, answer_prompt="v1", empty_fix=False)
    cfg = m.fast_config
    view = ItemView.build(item, records_for(item), HashEmbedder(), "model", notes=cfg.notes)
    direct = (fast.run_fast_a if design == "FAST-A" else fast.run_fast_b)(view, FakeChat(reading_fn), Trace(), cfg)
    res = m.ask(QUESTION, "alice", mode="fast", question_date=QDATE)
    assert res["design"] == design
    assert oids_of(m, res["citations"]) == sorted(direct["evidence_ids"])
    assert res["answer"] == direct["prediction"]
    assert direct["evidence_ids"]
    # exact stored text
    texts = {r["text"] for s in m.export("alice")["sessions"] for r in s["rounds"]}
    assert all(c["quote"] in texts for c in res["citations"])
    m.close()


def test_fast_without_notes_view_matches_lex_design(lib):
    m = lib(model=False)
    item = pilot_item()
    view = ItemView.build(item, None, HashEmbedder(), "lex", notes=False)
    cfg = m.fast_b_config
    ret = view.retrieve(QUESTION)
    seeds = view.seed_rounds(ret, cfg.n_candidates)
    qk = view.question_keys(QUESTION)
    expect = view.rank(view.expand(qk, seeds, ret.round_scores, cfg.hop_limit), ret.round_scores, qk)[:5]
    hits = m.search(QUESTION, "alice", limit=5)
    by_id = {r["id"]: i for i, r in enumerate(r for s in m.export("alice")["sessions"] for r in s["rounds"])}
    assert [by_id[h["source_id"]] for h in hits] == expect
    m.close()


def test_lex_ask_matches_fast_b_lex(lib):
    m = lib(model=False)
    m.chat = FakeChat(reading_fn)                       # a model for ask, but the history was stored without notes
    item = pilot_item()
    view = ItemView.build(item, None, HashEmbedder(), "lex", notes=False)
    direct = fast.run_fast_b_lex(view, FakeChat(reading_fn), Trace(), m.fast_b_config)
    res = m.ask(QUESTION, "alice", question_date=QDATE)
    assert res["design"] == "FAST-B-lex"
    assert oids_of(m, res["citations"]) == sorted(direct["evidence_ids"]) and res["answer"] == direct["prediction"]
    m.close()


def test_deep_matches_opm_r(lib):
    m = lib()
    item = pilot_item()
    ix = ItemIndex.from_item(item, HashEmbedder())
    direct = deep.run_item(FakeChat(reading_fn), "OPM-R", item, ix, Trace())
    res = m.ask(QUESTION, "alice", mode="deep", question_date=QDATE)
    assert res["design"] == "OPM-R"
    assert oids_of(m, res["citations"]) == sorted(direct["evidence_oids"]) and res["answer"] == direct["prediction"]
    assert direct["pins"]
    m.close()


def test_model_view_matches_harness_ranking(lib):
    m = lib()
    item = pilot_item()
    direct = ItemView.build(item, records_for(item), HashEmbedder(), "model", notes=True)
    via = m._view(m._corpus("alice", QUESTION, QDATE), m.fast_config)
    assert via.mode == "model" and via.notes_on
    a, b = direct.retrieve(QUESTION), via.retrieve(QUESTION)
    assert a.unit_order == b.unit_order and list(a.round_scores) == list(b.round_scores)
    assert direct.skeletons == via.skeletons and [n.text for n in direct.notes] == [n.text for n in via.notes]
    m.close()


def test_lexical_fallback_and_search_use_fast_b_config(lib):
    from opmem.fast import FastConfig
    m = lib(model=False)
    m.chat = FakeChat(reading_fn)
    m.fast_config = FastConfig(n_candidates=20, evidence_cap=20)
    m.fast_b_config = FastConfig(n_candidates=10, evidence_cap=10)
    res = m.ask(QUESTION, "alice", question_date=QDATE)
    assert res["design"] == "FAST-B-lex" and len(res["citations"]) == 10
    assert len(m.search(QUESTION, "alice", limit=15)) == 15           # padded beyond cap; ranking path used fast_b seeds
    m.fast_b_config = FastConfig(n_candidates=10, evidence_cap=12)
    assert len(m.ask(QUESTION, "alice", question_date=QDATE)["citations"]) == 12
    m.close()


def test_question_date_default_is_now_and_datetime_is_formatted(lib):
    m = lib()
    c = m._corpus("alice", "q")
    assert c.item["question_date"] != QDATE and "(" in c.item["question_date"]
    assert m._corpus("alice", "q", NOW).item["question_date"] == QDATE
    assert m._corpus("alice", "q", "2030/01/01 (Tue) 00:00").item["question_date"] == "2030/01/01 (Tue) 00:00"
    m.close()
