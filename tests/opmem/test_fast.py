import json
import re

import pytest

from opmem import deep
from opmem.embed import HashEmbedder
from opmem.fast import (MISSING_INSTRUCTION, FastConfig, run_fast_a, run_fast_b, run_fast_b_lex, split_missing)
from opmem.itemview import NOTES_HEADER, ItemView, item_sessions
from opmem.llm import FakeChat
from opmem.trace import Trace
from opmem.writetime import WRITE_PROMPT_VERSION

SESSIONS = [
    ("2023/05/01", ["I bought a Zorblax today at the market.", "The Zorblax costs 40 dollars."]),
    ("2023/05/02", ["Weather is nice in Lisbon.", "Lisbon trip planning for summer."]),
    ("2023/05/03", ["My cat Mittens sleeps a lot.", "Mittens ate fish."]),
    ("2023/05/04", ["I returned the Zorblax to Quentin Store.", "Quentin Store gave a refund of 40 dollars."]),
] + [(f"2023/06/{i + 1:02d}", [f"Filler talk number {i} about gardening.", f"More filler chatter {i} about bread."])
     for i in range(8)] + [("2023/07/01", ["Quantaro invoice arrived today.", "Quantaro was paid."])]
QUESTION = "What Zorblax did I buy at the market?"


def make_item(question=QUESTION):
    origins = []
    for k, (date, texts) in enumerate(SESSIONS):
        for t in texts:
            origins.append({"oid": len(origins), "sid": f"S{k + 1}", "date": date, "text": t})
    return {"item_id": "q", "bench": "longmemeval", "qtype": "x", "question": question, "question_date": "2023/08/01",
            "answer": "a", "abstention": False, "origins": origins, "gold_sids": []}


def make_view(mode="model", notes=True):
    item = make_item()
    recs = {}
    for s in item_sessions(item):
        nts = [{"text": f"Note for {s['sid']}: {s['texts'][0][:30]}", "rounds": [1]}] if s["sid"] in ("S1", "S4") else []
        recs[s["key"]] = {"key": s["key"], "prompt_version": WRITE_PROMPT_VERSION, "skeleton": [], "notes": nts}
    return item, ItemView.build(item, recs, HashEmbedder(), mode, notes=notes)


def read_reply(item, ids, pin_word="Zorblax", lookups=("Quentin Store",)):
    """Pin every shown excerpt mentioning pin_word, quoting its whole text."""
    pins = [{"id": i, "quote": item["origins"][i]["text"]} for i in ids if pin_word in item["origins"][i]["text"]]
    return json.dumps({"pins": pins, "lookups": list(lookups) if pins else [], "complete": False})


def excerpt_ids(msg):
    return [int(x) for x in re.findall(r'<excerpt id="(\d+)"', msg)]


def reading(msgs):
    return msgs[0]["content"].startswith("You are the reading module")


def fake_a(item, answer="forty dollars", read=None):
    def fn(msgs, mt, role):
        if reading(msgs):
            return (read or read_reply)(item, excerpt_ids(msgs[1]["content"]))
        return answer
    return FakeChat(fn)


def test_config_ranges_and_id():
    FastConfig()
    for kw in ({"n_candidates": 4}, {"n_candidates": 21}, {"read_batch": 1}, {"read_batch": 11}, {"fault_limit": -1},
               {"fault_limit": 13}, {"hop_limit": 0}, {"hop_limit": 3}, {"evidence_cap": 9}, {"evidence_cap": 21},
               {"read_max_tokens": 511}, {"read_max_tokens": 3073}, {"notes": 1}, {"n_candidates": True},
               {"n_candidates": 5.0}):
        with pytest.raises(ValueError):
            FastConfig(**kw)
    FastConfig(n_candidates=5, read_batch=2, fault_limit=0, hop_limit=1, evidence_cap=10, read_max_tokens=512)
    FastConfig(n_candidates=20, read_batch=10, fault_limit=12, hop_limit=2, evidence_cap=20, read_max_tokens=3072)
    assert FastConfig().config_id() == FastConfig().config_id() != FastConfig(hop_limit=1).config_id()
    assert len(FastConfig().config_id()) == 12


def test_fast_a_pins_faults_and_answers():
    item, view = make_view()
    chat = fake_a(item)
    tr = Trace()
    cfg = FastConfig(n_candidates=5, read_batch=2, fault_limit=4, evidence_cap=10)
    rec = run_fast_a(view, chat, tr, cfg)
    assert rec["prediction"] == "forty dollars" and not rec["fallback"] and rec["pins_rejected"] == 0
    seeds = rec["seed_ids"]
    assert len(seeds) == 5 and {0, 1, 6} & set(seeds)
    pinned = {p["oid"] for p in rec["pins"]}
    assert pinned == {o for o in seeds if "Zorblax" in item["origins"][o]["text"]} and all(p["exact"] for p in rec["pins"])
    # fault keys: "zorblax" (in an exact pin) and the lookup "Quentin Store"
    linked = set(view.entity_index["zorblax"]) | set(view.entity_index["quentin store"])
    assert rec["fault_ids"] and set(rec["fault_ids"]) <= linked - set(seeds) and len(rec["fault_ids"]) <= 4
    assert 7 in rec["fault_ids"] or 7 in seeds
    # the answer shows the pinned rounds (fault rounds mentioning Zorblax are pinned too) and the verified quotes
    assert set(rec["evidence_ids"]) == {p["oid"] for p in rec["pins"]}
    answer_call = [c for c in chat.calls if c[2] == "answer"]
    assert len(answer_call) == 1 and "Key statements pinned from these excerpts:" in answer_call[0][0][1]["content"]
    assert [c[1] for c in chat.calls if c[2] != "answer"] == [2048] * (len(chat.calls) - 1)
    assert chat.calls[-1][2] == "answer" and chat.calls[-1][1] == deep.ANSWER_MAX_TOKENS


def test_fast_a_read_batches_are_parallel_steps_and_bounded():
    item, view = make_view()
    chat = fake_a(item)
    tr = Trace()
    rec = run_fast_a(view, chat, tr, FastConfig(n_candidates=7, read_batch=2, fault_limit=6))
    reads = [c for c in tr.calls if c.step == "read"]
    faults = [c for c in tr.calls if c.step == "fault"]
    assert len(reads) == 4 and len(faults) >= 1                    # 7 candidates in windows of 2; several windows per step
    assert all(c.role == "read" for c in reads) and all(c.role == "fault_read" for c in faults)
    assert tr.model_steps_in_a_row == 3 <= 3
    names = [s["name"] for s in tr.steps_summary()]
    assert names == ["retrieve", "read", "fault", "answer"]
    assert rec["fault_ids"]
    # no retry anywhere: every read window was one call
    assert len(tr.calls) == len(reads) + len(faults) + 1


def test_fast_a_window_prompt_is_the_pilots_with_nothing_pinned():
    item, view = make_view()
    chat = fake_a(item)
    run_fast_a(view, chat, Trace(), FastConfig(n_candidates=5, read_batch=5, fault_limit=0))
    msgs = chat.calls[0][0]
    assert msgs[0]["content"] == deep.READ_SYSTEM.format(who=deep.WHO["longmemeval"])
    assert msgs[1]["content"].startswith(f"Question (asked 2023/08/01): {QUESTION}\n\nPhrases already looked up: (none)"
                                         "\n\nPinned so far:\n(none)\n\nExcerpts:\n\n<excerpt id=")
    ids = excerpt_ids(msgs[1]["content"])
    assert ids == sorted(ids)                                        # a window is shown in id order


def test_fast_a_no_fault_round_when_limit_zero():
    item, view = make_view()
    tr = Trace()
    rec = run_fast_a(view, fake_a(item), tr, FastConfig(n_candidates=5, fault_limit=0))
    assert rec["fault_ids"] == [] and tr.model_steps_in_a_row == 2


def test_fast_a_fallback_without_pins_shows_candidates_up_to_cap():
    item, view = make_view()
    chat = fake_a(item, read=lambda item, ids: json.dumps({"pins": [], "lookups": [], "complete": False}))
    tr = Trace()
    rec = run_fast_a(view, chat, tr, FastConfig(n_candidates=12, evidence_cap=10))
    assert rec["fallback"] and rec["pins"] == [] and rec["evidence_ids"] == sorted(rec["seed_ids"][:10])
    assert len(rec["evidence_ids"]) == 10 and tr.model_steps_in_a_row == 2     # no fault round: nothing to follow


def test_fast_a_inexact_quote_selects_round_but_is_rejected():
    item, view = make_view()
    chat = fake_a(item, read=lambda item, ids: json.dumps(
        {"pins": [{"id": ids[0], "quote": "this is not in the text"}], "lookups": [], "complete": False}))
    rec = run_fast_a(view, chat, Trace(), FastConfig(n_candidates=5, read_batch=5, fault_limit=0))
    assert rec["pins_rejected"] == 1 and rec["pins"][0]["exact"] is False and not rec["fallback"]
    user = [c for c in chat.calls if c[2] == "answer"][0][0][1]["content"]
    assert "(none verified)" in user


def test_fast_a_evidence_cap():
    item, view = make_view()
    everything = lambda item, ids: json.dumps({"pins": [{"id": i, "quote": item["origins"][i]["text"]} for i in ids],
                                               "lookups": [], "complete": False})
    chat = fake_a(item, read=everything)
    rec = run_fast_a(view, chat, Trace(), FastConfig(n_candidates=20, read_batch=10, fault_limit=0, evidence_cap=10))
    assert len(rec["pins"]) == 20 and len(rec["evidence_ids"]) == 10 and set(rec["evidence_ids"]) <= set(rec["seed_ids"])
    # equal pin counts: the latest rounds are kept (deep.Memory.evidence's rule)
    assert rec["evidence_ids"] == sorted(sorted(rec["seed_ids"], key=lambda o: -o)[:10])


def test_fast_a_salvages_truncated_read_reply_without_retry():
    item, view = make_view()
    cut = lambda item, ids: ('{"pins": [{"id": %d, "quote": "%s"}, {"id": %d, "quo' %
                             (ids[0], item["origins"][ids[0]]["text"], ids[-1]))
    chat = fake_a(item, read=cut)
    tr = Trace()
    rec = run_fast_a(view, chat, tr, FastConfig(n_candidates=5, read_batch=5, fault_limit=0))
    assert len(rec["pins"]) == 1 and rec["pins"][0]["exact"] and not rec["fallback"]
    assert len([c for c in chat.calls if c[2].endswith("retry")]) == 0 and tr.n_model_calls == 2


def test_fast_a_unparseable_read_reply_yields_no_pins_and_no_retry():
    item, view = make_view()
    chat = fake_a(item, read=lambda item, ids: "I cannot help with that")
    tr = Trace()
    rec = run_fast_a(view, chat, tr, FastConfig(n_candidates=5, read_batch=5))
    assert rec["fallback"] and tr.n_model_calls == 2 and tr.model_steps_in_a_row == 2


def test_fast_a_notes_in_answer_only_for_shown_sessions():
    item, view = make_view()
    chat = fake_a(item)
    rec = run_fast_a(view, chat, Trace(), FastConfig(n_candidates=5, evidence_cap=10, notes=True))
    user = [c for c in chat.calls if c[2] == "answer"][0][0][1]["content"]
    assert NOTES_HEADER in user and rec["notes_shown"]
    shown_sids = {item["origins"][o]["sid"] for o in rec["evidence_ids"]}
    assert {view.notes[j].sid for j in rec["notes_shown"]} == shown_sids & {"S1", "S4"}
    _, view2 = make_view(notes=False)
    chat2 = fake_a(item)
    rec2 = run_fast_a(view2, chat2, Trace(), FastConfig(n_candidates=5, notes=False))
    assert rec2["notes_shown"] == [] and NOTES_HEADER not in [c for c in chat2.calls if c[2] == "answer"][0][0][1]["content"]
    with pytest.raises(ValueError, match="notes"):
        run_fast_a(view, fake_a(item), Trace(), FastConfig(notes=False))


# ------------------------------------------------------------------ FAST-B


def fake_b(answers):
    it = iter(answers)
    return FakeChat(lambda msgs, mt, role: next(it))


def test_fast_b_one_answer_call_with_missing_instruction():
    item, view = make_view()
    chat = fake_b(["The Zorblax."])
    tr = Trace()
    cfg = FastConfig(n_candidates=5, hop_limit=2, evidence_cap=10)
    rec = run_fast_b(view, chat, tr, cfg)
    assert rec["prediction"] == "The Zorblax." and not rec["second_call_used"] and rec["missing"] == ""
    assert len(chat.calls) == 1 and chat.calls[0][2] == "answer" and chat.calls[0][1] == deep.ANSWER_MAX_TOKENS
    assert chat.calls[0][0][0]["content"].endswith("\n" + MISSING_INSTRUCTION)
    base = deep.ANSWER_SYSTEM.format(who=deep.WHO["longmemeval"], now="The question is asked on 2023/08/01.")
    assert chat.calls[0][0][0]["content"] == base + "\n" + MISSING_INSTRUCTION
    assert tr.model_steps_in_a_row == 1 and [s["name"] for s in tr.steps_summary()] == ["retrieve", "answer"]
    assert set(rec["seed_ids"]) <= set(range(len(item["origins"]))) and 0 < len(rec["evidence_ids"]) <= 10
    assert rec["pins"] == [] and rec["fault_ids"] == [] and rec["fallback"] is False


def test_fast_b_expands_through_skeleton_and_respects_cap():
    item, view = make_view(notes=False)
    ret = view.retrieve(item["question"])
    seeds = view.seed_rounds(ret, 5)
    rec = run_fast_b(view, fake_b(["x"]), Trace(), FastConfig(n_candidates=5, hop_limit=2, evidence_cap=20, notes=False))
    assert rec["seed_ids"] == seeds
    shown = set(rec["evidence_ids"])
    cand = view.expand(view.question_keys(item["question"]), seeds, ret.round_scores, 2)
    assert shown == set(cand) and len(cand) > len(seeds)             # expansion added rounds through shared keys
    assert len(cand) <= len(seeds) + 2 * 6                           # at most the fanout cap per hop
    cap10 = run_fast_b(view, fake_b(["x"]), Trace(), FastConfig(n_candidates=20, hop_limit=2, evidence_cap=10, notes=False))
    assert len(cap10["seed_ids"]) == 20 and len(cap10["evidence_ids"]) == 10          # 20 seeds, 10 shown
    one_hop = view.expand(view.question_keys(item["question"]), seeds, ret.round_scores, 1)
    assert len(one_hop) <= len(seeds) + 6


def test_fast_b_missing_triggers_second_call_and_is_stripped():
    item, view = make_view(notes=False)
    chat = fake_b(["It was a Zorblax.\nMISSING: Quantaro", "The Quantaro invoice is paid.\nMISSING: none"])
    tr = Trace()
    cfg = FastConfig(n_candidates=5, hop_limit=1, evidence_cap=10, notes=False)
    first = run_fast_b(view, fake_b(["x"]), Trace(), cfg)
    assert 24 not in first["evidence_ids"] and 25 not in first["evidence_ids"]
    rec = run_fast_b(view, chat, tr, cfg)
    assert rec["second_call_used"] and rec["missing"] == "Quantaro" and tr.model_steps_in_a_row == 2 <= 2
    assert rec["prediction"] == "The Quantaro invoice is paid." and "MISSING" not in rec["prediction"]
    assert len(chat.calls) == 2 and {24, 25} & set(rec["evidence_ids"]) and len(rec["evidence_ids"]) <= 10
    second_ids = excerpt_ids(chat.calls[1][0][1]["content"])
    assert {24, 25} & set(second_ids) and second_ids == rec["evidence_ids"]


@pytest.mark.parametrize("reply", ["Answer.", "Answer.\nMISSING: none", "Answer.\nMISSING:", "Answer.\nMISSING: N/A",
                                   "Answer.\nMISSING: \"nothing\""])
def test_fast_b_no_second_call_without_a_name(reply):
    item, view = make_view(notes=False)
    chat = fake_b([reply])
    rec = run_fast_b(view, chat, Trace(), FastConfig(n_candidates=5, notes=False))
    assert len(chat.calls) == 1 and not rec["second_call_used"] and rec["prediction"] == "Answer." and rec["missing"] == ""


def test_fast_b_no_second_call_when_the_missing_name_matches_nothing():
    item, view = make_view(notes=False)
    chat = fake_b(["A.\nMISSING: Unheardof Person"])
    rec = run_fast_b(view, chat, Trace(), FastConfig(n_candidates=5, notes=False))
    assert len(chat.calls) == 1 and not rec["second_call_used"] and rec["missing"] == "Unheardof Person"
    assert rec["prediction"] == "A."


def test_split_missing():
    assert split_missing("a\nb\nMISSING: Quentin Store") == ("a\nb", "Quentin Store")
    assert split_missing("**MISSING:** <Bob>")[1] == "Bob"
    assert split_missing("missing: x")[0] == "" and split_missing("no marker") == ("no marker", "")
    assert split_missing("x\nMISSING: None.") == ("x", "")


def test_fast_b_shows_notes_of_shown_sessions():
    item, view = make_view()
    chat = fake_b(["a"])
    rec = run_fast_b(view, chat, Trace(), FastConfig(n_candidates=5, evidence_cap=10))
    user = chat.calls[0][0][1]["content"]
    assert NOTES_HEADER in user and rec["notes_shown"]
    assert all(f"- ({view.notes[j].sid}, {view.notes[j].date}) {view.notes[j].text}" in user for j in rec["notes_shown"])


def test_fast_b_lex_has_no_notes_and_no_write_time_calls():
    item = make_item()
    view = ItemView.build(item, None, HashEmbedder(), "lex")
    chat = fake_b(["lexical answer"])
    tr = Trace()
    rec = run_fast_b_lex(view, chat, tr, FastConfig(n_candidates=5))
    assert rec["prediction"] == "lexical answer" and rec["notes_shown"] == []
    assert [c[2] for c in chat.calls] == ["answer"] and NOTES_HEADER not in chat.calls[0][0][1]["content"]
    assert tr.model_steps_in_a_row == 1
    _, model_view = make_view()
    with pytest.raises(ValueError):
        run_fast_b_lex(model_view, fake_b(["x"]), Trace(), FastConfig())


# ------------------------------------------------------------------ fix round


def test_split_missing_inline_and_none_with_trailing_words():
    assert split_missing("The answer is 3. MISSING: Bob") == ("The answer is 3.", "Bob")
    assert split_missing("line one\nThe answer is 3. MISSING: Bob") == ("line one\nThe answer is 3.", "Bob")
    assert split_missing("MISSING: none, the excerpts suffice") == ("", "")
    assert split_missing("Done.\nMISSING: nothing else is needed") == ("Done.", "")
    assert split_missing("Done. MISSING: N/A") == ("Done.", "")
    assert split_missing("Nothing is missing here.") == ("Nothing is missing here.", "")     # no marker with a colon
    assert split_missing("MISSING: first\nmore text\nMISSING: second")[1] == "second"


def test_fast_b_inline_missing_triggers_second_call():
    item, view = make_view(notes=False)
    chat = fake_b(["It was a Zorblax. MISSING: Quantaro", "Paid. MISSING: none, enough"])
    rec = run_fast_b(view, chat, Trace(), FastConfig(n_candidates=5, hop_limit=1, evidence_cap=10, notes=False))
    assert rec["second_call_used"] and rec["missing"] == "Quantaro" and rec["prediction"] == "Paid."


def test_check_notes_must_match_how_the_view_was_built():
    item, view_notes = make_view(notes=True)
    _, view_plain = make_view(notes=False)
    assert view_notes.notes_requested and not view_plain.notes_requested
    for run in (run_fast_a, run_fast_b):
        with pytest.raises(ValueError, match="notes"):
            run(view_notes, fake_a(item), Trace(), FastConfig(notes=False))
        with pytest.raises(ValueError, match="notes"):
            run(view_plain, fake_a(item), Trace(), FastConfig(notes=True))
    lex = ItemView.build(item, None, HashEmbedder(), "lex")
    assert not lex.notes_requested
    run_fast_b_lex(lex, fake_b(["x"]), Trace(), FastConfig(notes=True))      # forced off, no error


def test_fault_round_message_shows_pins_so_far_and_phrases_looked_up():
    item, view = make_view()
    chat = fake_a(item)
    run_fast_a(view, chat, Trace(), FastConfig(n_candidates=5, read_batch=5, fault_limit=4))
    faults = [c for c in chat.calls if c[2] == "fault_read"]
    assert faults
    user = faults[0][0][1]["content"]
    assert "Phrases already looked up: quentin store" in user
    assert 'Pinned so far:\n- (' in user and "Zorblax" in user.split("Excerpts:")[0]


def test_fault_keys_skip_common_keys():
    texts = [f"Zorblax filler talk {'a' * i}" for i in range(20)]
    origins = [{"oid": i, "sid": f"S{i}", "date": "2023/01/01", "text": t} for i, t in enumerate(texts)]
    item = {"item_id": "q", "bench": "longmemeval", "qtype": "x", "question": "Zorblax", "question_date": "2023/02/01",
            "answer": "a", "abstention": False, "origins": origins, "gold_sids": []}
    view = ItemView.build(item, None, HashEmbedder(), "lex")
    assert len(view.entity_index["zorblax"]) == 20 > max(8, 20 // 8)
    chat = fake_a(item, read=lambda item, ids: read_reply(item, ids, lookups=()))
    rec = run_fast_a(view, chat, Trace(), FastConfig(n_candidates=5, notes=False, fault_limit=6))
    assert rec["pins"] and rec["fault_ids"] == []


def test_pin_naming_an_id_from_another_window_is_rejected():
    item, view = make_view()
    cands = view.candidate_rounds(view.retrieve(item["question"]), 4)
    first, other = sorted(cands[:2]), sorted(cands[2:])

    def read(item, ids):
        if set(ids) == set(first):
            return json.dumps({"pins": [{"id": other[0], "quote": item["origins"][other[0]]["text"]}], "lookups": []})
        return json.dumps({"pins": [], "lookups": []})
    chat = fake_a(item, read=read)
    rec = run_fast_a(view, chat, Trace(), FastConfig(n_candidates=5, read_batch=2, fault_limit=0, notes=True))
    assert rec["seed_ids"][:4] == cands and rec["pins"] == [] and rec["fallback"]


def test_evidence_cap_below_pinned_rounds_keeps_most_pinned_then_latest_with_their_quotes():
    item, view = make_view(notes=False)
    cands = view.candidate_rounds(view.retrieve(item["question"]), 20)
    low = min(cands)

    def read(item, ids):
        pins = [{"id": i, "quote": item["origins"][i]["text"]} for i in ids]
        if low in ids:                                           # a second, distinct exact quote for the lowest round
            pins.append({"id": low, "quote": item["origins"][low]["text"].split()[0]})
        return json.dumps({"pins": pins, "lookups": []})
    chat = fake_a(item, read=read)
    rec = run_fast_a(view, chat, Trace(), FastConfig(n_candidates=20, read_batch=10, fault_limit=0, evidence_cap=10, notes=False))
    rest = sorted((o for o in cands if o != low), reverse=True)[:9]
    assert rec["evidence_ids"] == sorted([low] + rest) and len(rec["pins"]) == 21     # pins are all kept in the record
    user = [c for c in chat.calls if c[2] == "answer"][0][0][1]["content"]
    quotes = user.split("Key statements pinned from these excerpts:\n")[1].split("\n\nQuestion:")[0].splitlines()
    ids = [int(re.search(r"excerpt (\d+)\)", q).group(1)) for q in quotes]
    assert sorted(ids) == sorted([low, low] + rest) and set(ids) == set(rec["evidence_ids"])


def test_inline_lowercase_missing_is_prose_not_a_marker():
    text = "You have 2 bags; the only one missing: the red one."
    assert split_missing(text) == (text, "")
