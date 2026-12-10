"""Alpha 2 (changes 1, 2, 3): empty-answer fix, answer prompt v2, question-ranked notes; and that a
configuration written without these keys (the frozen B5) still behaves exactly as in the speed test."""
import hashlib
import json
from dataclasses import replace

import pytest

from opmem import deep
from opmem.embed import HashEmbedder
from opmem.fast import (ANSWER_PROMPTS, MISSING_INSTRUCTION, FastConfig, run_fast_a, run_fast_b, run_fast_b_lex,
                        split_missing)
from opmem.itemview import NOTES_HEADER, ItemView, item_sessions
from opmem.llm import FakeChat
from opmem.trace import Trace
from opmem.writetime import WRITE_PROMPT_VERSION

from .b5_snapshot import FIXTURE, b5, capture
from .test_fast import QUESTION, fake_b, make_item, make_view

V2_SHA256 = "9ee9c8b3143f15e954d37a9f5c47341f6fb1d4865a683ed09d1ad4a49ccc6580"


# ------------------------------------------------------------------ alpha 1 is reproduced by the frozen B5


def test_b5_without_alpha2_keys_reproduces_the_speed_test_prompts_and_results():
    """The fixture was captured with the frozen speed-test code (plain, MISSING + second call, MISSING-only and
    lexical scenarios, with notes): every model message, token limit, role and result field must be identical."""
    want = json.loads(FIXTURE.read_text(encoding="utf-8"))
    got = capture()
    assert set(got) == set(want) == {"plain", "missing_second", "only_missing", "lex"}
    for name in want:
        assert got[name]["calls"] == want[name]["calls"], name
        assert got[name]["result"] == want[name]["result"], name
    assert want["only_missing"]["result"]["prediction"] == "Paid."                    # alpha 1's second-call behaviour
    assert any("Session notes" in c[0][1]["content"] for c in want["plain"]["calls"])


def test_b5_dataclass_defaults_are_alpha_1():
    cfg = FastConfig(**b5())
    assert (cfg.answer_prompt, cfg.empty_fix, cfg.notes_mode, cfg.notes_k) == ("v1", False, "sessions", 0)


def test_alpha1_empty_reply_is_still_empty_without_the_fix():
    _, view = make_view(notes=False)
    rec = run_fast_b(view, fake_b(["MISSING: Max"]), Trace(), FastConfig(notes=False, n_candidates=5))
    assert rec["prediction"] == "" and rec["empty_fix"] is None


def test_ranked_modes_need_notes_k():
    for mode in ("ranked", "sessions+ranked"):
        with pytest.raises(ValueError, match="notes_k"):
            FastConfig(notes_mode=mode, notes_k=0)
        FastConfig(notes_mode=mode, notes_k=1)
        FastConfig(notes=False, notes_mode=mode, notes_k=0)                  # notes off: the knob is moot
    FastConfig(notes_mode="sessions", notes_k=0)


def test_fast_a_refuses_alpha2_answer_changes():
    item, view = make_view()
    for kw in ({"answer_prompt": "v2"}, {"empty_fix": True}):
        chat = FakeChat(lambda m, t, r: "x")
        with pytest.raises(ValueError, match="FAST-A"):
            run_fast_a(view, chat, Trace(), FastConfig(**kw))
        assert chat.calls == []


def test_config_validation_of_alpha2_knobs():
    for kw in ({"answer_prompt": "v3"}, {"answer_prompt": 2}, {"empty_fix": 1}, {"notes_mode": "all"},
               {"notes_k": -1}, {"notes_k": 61}, {"notes_k": 1.5}, {"notes_k": True}):
        with pytest.raises(ValueError):
            FastConfig(**kw)
    FastConfig(answer_prompt="v2", empty_fix=True, notes_mode="sessions+ranked", notes_k=60)
    with pytest.raises(ValueError):
        FastConfig(notes_mode="ranked", notes_k=0)


# ------------------------------------------------------------------ change 1: the empty-answer fix


def fixed(**kw):
    return FastConfig(n_candidates=5, evidence_cap=10, notes=False, empty_fix=True, **kw)


@pytest.mark.parametrize("prompt", ["v1", "v2"])
def test_empty_fix_never_empty_when_every_reply_is_missing(prompt):
    _, view = make_view(notes=False)
    chat = FakeChat(lambda msgs, mt, role: "MISSING: Max")
    tr = Trace()
    rec = run_fast_b(view, chat, tr, fixed(answer_prompt=prompt))
    assert rec["prediction"].strip() and tr.model_steps_in_a_row <= 2
    # "Max" matches nothing in the index: no second call; one plain re-answer (this scripted model repeats itself, and
    # the re-answer is used as the model gave it, as in the reference design)
    assert len(chat.calls) == 2 and rec["empty_fix"] == "plain_reanswer" and rec["second_call_used"] is False
    assert rec["prediction"] == "MISSING: Max"


def test_plain_reanswer_has_no_missing_instruction_and_the_same_evidence():
    _, view = make_view(notes=False)
    it = iter(["MISSING: Max", "The Zorblax."])
    chat = FakeChat(lambda msgs, mt, role: next(it))
    rec = run_fast_b(view, chat, Trace(), fixed(answer_prompt="v2"))
    assert rec["prediction"] == "The Zorblax." and rec["empty_fix"] == "plain_reanswer"
    first, again = chat.calls[0][0], chat.calls[1][0]
    assert first[0]["content"].endswith("\n" + MISSING_INSTRUCTION) and MISSING_INSTRUCTION not in again[0]["content"]
    assert again[0]["content"] == first[0]["content"][:-len("\n" + MISSING_INSTRUCTION)]
    assert first[1] == again[1]                                                        # same evidence and question
    it = iter(["MISSING: Max", "A plain answer."])
    chat = FakeChat(lambda msgs, mt, role: next(it))
    run_fast_b(view, chat, Trace(), fixed(answer_prompt="v1"))
    plain = deep.ANSWER_SYSTEM.format(who=deep.WHO["longmemeval"], now="The question is asked on 2023/08/01.")
    assert chat.calls[1][0][0]["content"] == plain


def test_empty_fix_after_a_second_call_makes_no_third_step():
    _, view = make_view(notes=False)
    chat = fake_b(["MISSING: Quantaro", "MISSING: Quantaro"])
    tr = Trace()
    rec = run_fast_b(view, chat, tr, fixed(hop_limit=1, answer_prompt="v2"))
    assert rec["second_call_used"] and len(chat.calls) == 2 and tr.model_steps_in_a_row == 2
    assert rec["prediction"] == "The history does not mention Quantaro." and rec["empty_fix"] == "+not_mentioned"


def test_empty_fix_without_a_name_and_empty_plain_reply():
    _, view = make_view(notes=False)
    it = iter(["MISSING: none", "   "])                                             # no name at all, blank re-answer
    rec = run_fast_b(view, FakeChat(lambda m, t, r: next(it)), Trace(), fixed())
    assert rec["prediction"] == "The history does not mention it." and rec["empty_fix"] == "plain_reanswer+not_mentioned"


def test_empty_fix_leaves_nonempty_answers_alone():
    _, view = make_view(notes=False)
    chat = fake_b(["It was a Zorblax."])
    rec = run_fast_b(view, chat, Trace(), fixed())
    assert rec["prediction"] == "It was a Zorblax." and rec["empty_fix"] is None and len(chat.calls) == 1


def test_empty_fix_on_the_lexical_path():
    item = make_item()
    lex = ItemView.build(item, None, HashEmbedder(), "lex")
    rec = run_fast_b_lex(lex, FakeChat(lambda m, t, r: "MISSING: Max"), Trace(), FastConfig(empty_fix=True, n_candidates=5))
    assert rec["prediction"].strip() and rec["notes_shown"] == []


# ------------------------------------------------------------------ change 2: answer prompt v2


def test_v2_prompt_is_verbatim():
    assert hashlib.sha256(ANSWER_PROMPTS["v2"].encode("utf-8")).hexdigest() == V2_SHA256


def test_v2_answer_system_prompt_with_who_now_and_the_unchanged_missing_instruction():
    _, view = make_view(notes=False)
    chat = fake_b(["The Zorblax."])
    run_fast_b(view, chat, Trace(), FastConfig(n_candidates=5, notes=False, answer_prompt="v2"))
    want = ANSWER_PROMPTS["v2"].format(who=deep.WHO["longmemeval"], now="The question is asked on 2023/08/01.")
    assert chat.calls[0][0][0]["content"] == want + "\n" + MISSING_INSTRUCTION
    assert chat.calls[0][0][1]["content"].endswith(f"Question: {QUESTION}")
    assert chat.calls[0][0][1]["content"].startswith("History excerpts:\n\n")
    assert "{who}" not in want and "{now}" not in want


def test_v2_second_call_uses_v2_too():
    _, view = make_view(notes=False)
    chat = fake_b(["A Zorblax. MISSING: Quantaro", "Paid."])
    run_fast_b(view, chat, Trace(), FastConfig(n_candidates=5, hop_limit=1, evidence_cap=10, notes=False,
                                               answer_prompt="v2"))
    assert len(chat.calls) == 2
    assert all(c[0][0]["content"].startswith("You answer a question about a long conversation history")
               and "may see notes written" in c[0][0]["content"] for c in chat.calls)


def test_deep_keeps_its_own_answer_prompt(tmp_path):
    from opmem import Memory
    from .lib_helpers import fake_chat, history
    chat = fake_chat()
    with Memory(str(tmp_path / "d.db"), model=chat, embedder=HashEmbedder()) as m:
        history(m)
        m.flush(30)
        n = len(chat.calls)
        res = m.ask("What is my Zorblax code?", "alice", mode="deep")
        answers = [c for c in chat.calls[n:] if c[2] == "answer"]
        assert res["config"] == "deep" and res["design"] == "OPM-R" and answers
        assert all(c[0][0]["content"].startswith(deep.ANSWER_SYSTEM.split("{who}")[0]) and
                   "may see notes" not in c[0][0]["content"] for c in answers)


# ------------------------------------------------------------------ change 3: ranked notes


def notes_view():
    """Every session has one note; the question matches the notes of two sessions that hold no matching round."""
    item = make_item()
    recs = {}
    for s in item_sessions(item):
        text = {"S2": "The user bought a Zorblax gadget for 40 dollars at the market",
                "S3": "The user bought a Zorblax at the market and paid 40 dollars"}.get(s["sid"],
                                                                                          f"Note about {s['sid']} gardening")
        recs[s["key"]] = {"key": s["key"], "prompt_version": WRITE_PROMPT_VERSION, "skeleton": [],
                          "notes": [{"text": text, "rounds": []}]}
    return item, ItemView.build(item, recs, HashEmbedder(), "model", notes=True)


def expected_ranked(view, k, have=()):
    n = view.n_rounds
    ret = view.retrieve(view.item["question"])
    return [u - n for u in ret.unit_order if u >= n and u - n not in have][:k]


@pytest.mark.parametrize("mode,k", [("ranked", 3), ("ranked", 60), ("sessions+ranked", 2), ("sessions", 0),
                                    ("sessions", 5)])
def test_ranked_notes_rule(mode, k):
    item, view = notes_view()
    chat = fake_b(["a"])
    rec = run_fast_b(view, chat, Trace(), FastConfig(n_candidates=5, evidence_cap=10, notes_mode=mode, notes_k=k))
    base = view.notes_for(rec["evidence_ids"]) if mode.startswith("sessions") else []
    want = sorted(set(base) | (set() if mode == "sessions" else set(expected_ranked(view, k, set(base)))))
    assert rec["notes_shown"] == want
    if mode == "sessions+ranked":
        assert len(want) == len(base) + min(k, len(view.notes) - len(base))        # k notes beyond the sessions' own
    user = chat.calls[0][0][1]["content"]
    block = view.format_notes(want)
    assert (block in user) if block else (NOTES_HEADER not in user)
    assert len(chat.calls) == 1                                          # no extra model call


def test_ranked_notes_come_from_any_session_in_history_order():
    item, view = notes_view()
    sessions_mode = run_fast_b(view, fake_b(["a"]), Trace(), FastConfig(n_candidates=5, evidence_cap=10))
    ranked = run_fast_b(view, fake_b(["a"]), Trace(), FastConfig(n_candidates=5, evidence_cap=10, notes_mode="ranked",
                                                                notes_k=2))
    assert len(ranked["notes_shown"]) == 2 and ranked["notes_shown"] == sorted(ranked["notes_shown"])
    assert set(ranked["notes_shown"]) <= {1, 2}                          # the two matching notes (S2, S3)
    assert ranked["notes_shown"] != sessions_mode["notes_shown"]
    both = run_fast_b(view, fake_b(["a"]), Trace(), FastConfig(n_candidates=5, evidence_cap=10,
                                                              notes_mode="sessions+ranked", notes_k=2))
    assert set(sessions_mode["notes_shown"]) <= set(both["notes_shown"])
    assert len(both["notes_shown"]) == len(sessions_mode["notes_shown"]) + 2


def test_ranked_notes_after_a_second_call_use_the_new_evidence_and_same_retrieval():
    item, view = notes_view()
    chat = fake_b(["A Zorblax. MISSING: Quantaro", "Paid."])
    rec = run_fast_b(view, chat, Trace(), FastConfig(n_candidates=5, hop_limit=1, evidence_cap=10, notes_mode="sessions+ranked",
                                                    notes_k=1))
    assert rec["second_call_used"]
    base = view.notes_for(rec["evidence_ids"])
    assert rec["notes_shown"] == sorted(set(base) | set(expected_ranked(view, 1, set(base))))


def test_ranked_notes_fast_a_and_off_when_notes_false():
    item, view = notes_view()
    rec = run_fast_a(view, FakeChat(lambda m, t, r: '{"pins": [], "lookups": []}' if r.startswith("read") else "a"),
                     Trace(), FastConfig(n_candidates=5, evidence_cap=10, notes_mode="ranked", notes_k=2))
    assert len(rec["notes_shown"]) == 2
    plain = ItemView.build(item, None, HashEmbedder(), "lex")
    rec2 = run_fast_b_lex(plain, fake_b(["a"]), Trace(), FastConfig(n_candidates=5, notes_mode="ranked", notes_k=30))
    assert rec2["notes_shown"] == []


def test_split_missing_unchanged():
    assert split_missing("MISSING: Max") == ("", "Max")
