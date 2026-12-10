import hashlib
import json
import re

import pytest

from opmem import deep
from opmem.deep import (ANSWER_SYSTEM, READ_SYSTEM, WHO, fmt_origins, run_item)
from opmem.embed import HashEmbedder
from opmem.index import ItemIndex
from opmem.llm import FakeChat
from opmem.trace import Trace

# sha256 of the pilot's prompt constants, computed once from the pilot source
PILOT_SHA256 = {
    "ANSWER_SYSTEM": "8d98dfc263ca813d431e5866d7c75308c6aba51387b9281667dd49064bd8b8cb",
    "READ_SYSTEM": "ed0fcc48e29828ec86a520f20580983eaecfeec937fafedce03d684e45ee0319",
    "WHO": "1f41801cf6e497ed2a6b4541637a0725b7d50c5ff4d401cbb823226a8813ef46",
}


def test_prompts_and_constants_identical_to_pilot():
    assert hashlib.sha256(ANSWER_SYSTEM.encode()).hexdigest() == PILOT_SHA256["ANSWER_SYSTEM"]
    assert hashlib.sha256(READ_SYSTEM.encode()).hexdigest() == PILOT_SHA256["READ_SYSTEM"]
    assert hashlib.sha256(json.dumps(WHO, sort_keys=True).encode()).hexdigest() == PILOT_SHA256["WHO"]
    assert (deep.K_RAG, deep.READ_WINDOW, deep.MAX_FAULT_ORIGINS, deep.MAX_LOOKUPS, deep.FAULT_TOP,
            deep.MAX_ANSWER_ORIGINS, deep.ANSWER_MAX_TOKENS, deep.READ_MAX_TOKENS) == (10, 5, 12, 8, 3, 20, 2048, 3072)


def make_item(n_alpha=10, n_zebra=4):
    texts = [f"alpha note {i}" for i in range(n_alpha)] + [f"zebra stripes {i}" for i in range(n_zebra)]
    origins = [{"oid": i, "sid": f"S{i + 1}", "date": f"2023/05/{i + 1:02d}", "text": t} for i, t in enumerate(texts)]
    return {"item_id": "q1", "bench": "longmemeval", "qtype": "single-session-user", "question": "alpha",
            "question_date": "2023/06/01", "answer": "x", "abstention": False, "origins": origins, "gold_sids": []}


def excerpt_ids(msg):
    return [int(x) for x in re.findall(r'<excerpt id="(\d+)"', msg)]


def reading(msgs):
    return msgs[0]["content"].startswith("You are the reading module")


def run(system, fn, item=None, delay=0.0):
    item = item or make_item()
    ix = ItemIndex.from_item(item, HashEmbedder())
    chat = FakeChat(fn, delay=delay)
    tr = Trace()
    rec = run_item(chat, system, item, ix, tr)
    return rec, chat, tr, ix


def test_rag_end_to_end():
    rec, chat, tr, ix = run("RAG", lambda m, mt, role: "  forty-two \n")
    assert rec["prediction"] == "forty-two"
    assert len(chat.calls) == 1 and chat.calls[0][2] == "answer" and chat.calls[0][1] == deep.ANSWER_MAX_TOKENS
    assert rec["evidence_oids"] == sorted(ix.hybrid("alpha")[:10]) == list(range(10))     # zebra texts are not shown
    user = chat.calls[0][0][1]["content"]
    assert user.startswith("History excerpts:\n\n<excerpt id=\"0\" date=\"2023/05/01\" session=\"S1\">")
    assert user.endswith("Question: alpha")
    assert "The question is asked on 2023/06/01." in chat.calls[0][0][0]["content"]
    assert [s["name"] for s in tr.steps_summary()] == ["retrieve", "answer"]
    assert tr.n_model_calls == 1 and tr.model_steps_in_a_row == 1


def opm_script(parse_fail=0):
    state = {"fail": parse_fail}

    def fn(msgs, mt, role):
        if not reading(msgs):
            return "42"
        ids = excerpt_ids(msgs[1]["content"])
        if 0 in ids:
            if state["fail"] > 0:
                state["fail"] -= 1
                return "I cannot produce json"
            return json.dumps({"pins": [{"id": 0, "quote": "alpha note 0"},
                                        {"id": 1, "quote": "this quote is not in the text"},
                                        {"id": 99, "quote": "out of window"}],
                               "lookups": ["Zebra", "zebra"], "complete": False})
        if 13 in ids:
            return json.dumps({"pins": [{"id": 13, "quote": "zebra stripes 3"}], "lookups": [], "complete": True})
        return json.dumps({"pins": [], "lookups": [], "complete": False})

    return fn


def test_opm_r_pins_faults_and_steps():
    rec, chat, tr, ix = run("OPM-R", opm_script())
    roles = [c[2] for c in chat.calls]
    assert roles == ["read", "read", "fault_read", "answer"]
    assert rec["lookups"] == ["zebra"] and rec["fault_oids"] == [13, 12, 11]
    assert [p["oid"] for p in rec["pins"]] == [0, 1, 13]
    assert [p["exact"] for p in rec["pins"]] == [True, False, True]
    assert rec["pins_rejected"] == 1 and rec["fallback"] is False
    assert rec["evidence_oids"] == [0, 1, 13]                   # a non-exact pin still selects its origin
    ans = chat.calls[-1][0][1]["content"]
    assert '- (2023/05/01, excerpt 0) "alpha note 0"' in ans
    assert '- (2023/05/14, excerpt 13) "zebra stripes 3"' in ans
    assert "this quote is not in the text" not in ans           # unverified quote is not shown as a statement
    assert '<excerpt id="1"' in ans and "Key statements pinned from these excerpts:" in ans
    assert rec["prediction"] == "42"
    # the second read call carries what was pinned so far; the fault read carries the looked-up phrase
    fault_user = chat.calls[2][0][1]["content"]
    assert "Phrases already looked up: zebra" in fault_user and 'alpha note 0"' in fault_user
    assert [s["name"] for s in tr.steps_summary()] == ["retrieve", "read", "fault", "answer"]
    assert tr.model_steps_in_a_row == 4 and tr.n_model_calls == 4
    by = {s["name"]: s["n_calls"] for s in tr.steps_summary()}
    assert by == {"retrieve": 0, "read": 2, "fault": 1, "answer": 1}
    assert [e["action"] for e in rec["events"]][0] == "retrieve"


def test_opm_r_parse_retry():
    rec, chat, tr, _ = run("OPM-R", opm_script(parse_fail=1))
    roles = [c[2] for c in chat.calls]
    assert roles == ["read", "read_retry", "read", "fault_read", "answer"]
    assert chat.calls[1][0][1]["content"].endswith("\n\nReply with one valid JSON object only.")
    assert rec["pins_rejected"] == 1 and rec["fault_oids"] == [13, 12, 11]


def test_opm_r_double_parse_failure_then_fallback():
    def fn(msgs, mt, role):
        return "no json" if reading(msgs) else "A"
    rec, chat, tr, ix = run("OPM-R", fn)
    roles = [c[2] for c in chat.calls]
    assert roles == ["read", "read_retry", "read", "read_retry", "answer"]
    assert rec["fallback"] is True and rec["pins"] == []
    assert rec["evidence_oids"] == sorted(ix.hybrid("alpha")[:10])
    ans = chat.calls[-1][0][1]["content"]
    assert "Key statements" not in ans and ans.count("<excerpt id=") == 10
    assert sum(e["action"] == "parse_error" for e in rec["events"]) == 2
    assert "fallback_no_pins" in [e["action"] for e in rec["events"]]


def test_opm_r_fallback_when_no_pins_and_empty_reply_logged():
    def fn(msgs, mt, role):
        return '{"pins": [], "lookups": [], "complete": false}' if reading(msgs) else ""
    rec, chat, tr, _ = run("OPM-R", fn)
    assert rec["fallback"] is True and rec["prediction"] == ""
    assert tr.n_model_calls == 3 and tr.n_empty == 1
    assert any(e["action"] == "empty_reply" and e["role"] == "answer" for e in rec["events"])


def test_lookup_cap_and_fault_budget():
    item = make_item(n_alpha=10, n_zebra=30)

    def fn(msgs, mt, role):
        if not reading(msgs):
            return "A"
        ids = excerpt_ids(msgs[1]["content"])
        if 0 in ids:
            return json.dumps({"pins": [], "lookups": [f"zebra stripes {i}" for i in range(12)], "complete": False})
        return json.dumps({"pins": [], "lookups": [], "complete": False})
    rec, chat, tr, _ = run("OPM-R", fn, item)
    assert len(rec["lookups"]) <= deep.MAX_LOOKUPS
    assert len(rec["fault_oids"]) <= deep.MAX_FAULT_ORIGINS


def test_fmt_origins_sorted_unique():
    it = make_item()
    s = fmt_origins(it, [3, 1, 3])
    assert s.index('id="1"') < s.index('id="3"') and s.count("<excerpt") == 2


def test_locomo_prompt_branch():
    it = make_item()
    it["bench"] = "locomo"
    rec, chat, *_ = run("RAG", lambda m, mt, role: "x", it)
    assert "The last session of the history is dated 2023/06/01." in chat.calls[0][0][0]["content"]
