import hashlib
import json

from opmem.llm import ChatResult, FakeChat
from opmem.writetime import (REASK, WRITE_MAX_TOKENS, WRITE_PROMPT_VERSION, WRITE_SYSTEM, lexical_skeleton,
                             process_sessions, salvage_lists, strip_speakers, session_key, split_session, write_session)

TEXTS = ["User: I met Maria Lopez in Porto on 2023-05-02.\nAssistant: Nice.", "User: We ate at Cafe Rua.\nAssistant: ok"]


def reply(**kw):
    return json.dumps(kw)


def test_write_session_parses_and_uses_local_numbers():
    obj = {"skeleton": [{"name": "Maria Lopez", "rounds": [1]}, {"name": "Cafe Rua", "rounds": [2, 1]}],
           "notes": [{"text": "Met Maria in Porto (2023-05-02).", "rounds": [1]}, {"text": "Ate at Cafe Rua.", "rounds": [2]}]}
    chat = FakeChat(lambda m, mt, role: reply(**obj))
    rec = write_session(chat, "2023/05/02", TEXTS)
    assert rec["key"] == session_key("2023/05/02", TEXTS)
    assert rec["prompt_version"] == WRITE_PROMPT_VERSION
    assert {e["name"]: e["rounds"] for e in rec["skeleton"]} == {"Maria Lopez": [1], "Cafe Rua": [1, 2]}
    assert [n["rounds"] for n in rec["notes"]] == [[1], [2]]
    assert rec["usage"]["calls"] == 1 and rec["usage"]["parse_errors"] == 0 and rec["usage"]["reasked"] == 0
    msgs, max_tokens, role = chat.calls[0]
    assert (max_tokens, role) == (WRITE_MAX_TOKENS, "write") and WRITE_MAX_TOKENS == 1536 and WRITE_PROMPT_VERSION == "write-v2"
    assert msgs[0]["content"] == WRITE_SYSTEM
    assert msgs[1]["content"].startswith("Session date: 2023/05/02") and "r1:\nUser: I met" in msgs[1]["content"]
    assert "r2:\nUser: We ate" in msgs[1]["content"]


def test_out_of_range_rounds_dropped_and_caps():
    obj = {"skeleton": [{"name": "Ghost", "rounds": [7]}, {"name": "Maria", "rounds": [1, 9, 0, "x", True]}],
           "notes": [{"text": "bad rounds", "rounds": [5]}] + [{"text": f"n{i} " + "x" * 400, "rounds": [2]} for i in range(8)]}
    rec = write_session(FakeChat(lambda m, mt, role: reply(**obj)), "d", TEXTS)
    assert [e["name"] for e in rec["skeleton"]] == ["Maria"] and rec["skeleton"][0]["rounds"] == [1]
    assert len(rec["notes"]) == 5                           # at most 5 notes per part
    assert rec["notes"][0] == {"text": "bad rounds", "rounds": []}      # no valid round: the note is kept, rounds empty
    assert all(len(n["text"]) <= 300 for n in rec["notes"])


def test_truncated_reply_is_salvaged_without_reask():
    cut = ('{"skeleton": [{"name": "Maria", "rounds": [1]}, {"name": "Rua", "rounds": [2]}], "notes": '
           '[{"text": "one", "rounds": [1]}, {"text": "two", "rou')
    chat = FakeChat(lambda m, mt, role: cut)
    rec = write_session(chat, "d", TEXTS)
    assert len(chat.calls) == 1 and rec["usage"]["reasked"] == 0
    assert [e["name"] for e in rec["skeleton"]] == ["Maria", "Rua"] and [n["text"] for n in rec["notes"]] == ["one"]


def test_salvage_lists_stops_at_first_bad_element():
    assert salvage_lists('{"notes": [{"text": "a"}, {"text": "b"}, oops, {"text": "c"}]}', ("notes",)) == \
        {"notes": [{"text": "a"}, {"text": "b"}]}
    assert salvage_lists("no json here") == {}


def test_reask_once_when_nothing_parses():
    good = reply(skeleton=[], notes=[{"text": "ok", "rounds": [1]}])
    replies = iter(["I cannot do that", good])
    chat = FakeChat(lambda m, mt, role: next(replies))
    rec = write_session(chat, "d", TEXTS)
    assert len(chat.calls) == 2 and rec["usage"]["reasked"] == 1 and rec["usage"]["parse_errors"] == 1
    assert chat.calls[1][0][1]["content"].endswith("Reply with one valid JSON object only.") and REASK.strip() in chat.calls[1][0][1]["content"]
    assert rec["notes"] == [{"text": "ok", "rounds": [1]}]


def test_both_replies_unparseable_gives_empty_record():
    chat = FakeChat(lambda m, mt, role: "nope")
    rec = write_session(chat, "d", TEXTS)
    assert len(chat.calls) == 2 and rec["skeleton"] == [] and rec["notes"] == [] and rec["usage"]["parse_errors"] == 2


def test_truncated_finish_reason_counted():
    class Cut:
        def chat(self, messages, max_tokens, *, role=""):
            return ChatResult(reply(skeleton=[], notes=[]), 10, 5, 0.0, 0.0, "length")
    assert write_session(Cut(), "d", TEXTS)["usage"]["truncated"] == 1


def test_session_key_stable_and_sensitive():
    k = session_key("d", ["a", "b"])
    assert k == session_key("d", ["a", "b"]) and len(k) == 64
    assert k != session_key("e", ["a", "b"]) and k != session_key("d", ["a", "c"]) and k != session_key("d", ["ab"])


def test_split_session_at_round_boundaries():
    assert split_session(["a", "b", "c"]) == [["a", "b", "c"]]
    assert split_session([]) == []
    big = ["x" * 13000] * 3                                   # 3250 tokens each: two do not fit in 6000
    assert split_session(big) == [[big[0]], [big[1]], [big[2]]]
    assert split_session(["x" * 9000, "y" * 9000, "z" * 100], max_tokens=4000) == [["x" * 9000], ["y" * 9000, "z" * 100]]


def test_long_session_parts_are_shifted_to_whole_session_numbers():
    texts = ["x" * 13000, "y" * 13000, "z" * 13000]

    def fn(msgs, mt, role):
        return reply(skeleton=[{"name": "Name" + msgs[1]["content"].split("r1:\n")[1][0], "rounds": [1]}],
                     notes=[{"text": "note", "rounds": [1]}])
    chat = FakeChat(fn)
    rec = write_session(chat, "d", texts)
    assert len(chat.calls) == 3 and rec["usage"]["calls"] == 3
    assert [n["rounds"] for n in rec["notes"]] == [[1], [2], [3]]
    assert {e["name"]: e["rounds"] for e in rec["skeleton"]} == {"Namex": [1], "Namey": [2], "Namez": [3]}


def test_lexical_skeleton_adds_aliases():
    ks = lexical_skeleton("I met Maria Lopez at Ostrand Ltd. on 2023-05-02.")
    assert "maria lopez" in ks and "ostrand" in ks and ks == sorted(ks)


def test_process_sessions_dedups_by_key():
    chat = FakeChat(lambda m, mt, role: reply(skeleton=[], notes=[{"text": "n", "rounds": [1]}]))
    sessions = [("d1", ["a"]), ("d2", ["b"]), ("d1", ["a"])]
    recs = process_sessions(chat, sessions, max_concurrency=4)
    assert len(chat.calls) == 2 and set(recs) == {session_key("d1", ["a"]), session_key("d2", ["b"])}


def test_round_numbers_accept_strings_and_r_prefix():
    obj = {"skeleton": [{"name": "Maria", "rounds": ["r1", "R2", "2", " r 1 "]}, {"name": "Cafe", "rounds": "r2"},
                        {"name": "Bad", "rounds": ["rx", "r9", None, 1.5]}],
           "notes": [{"text": "a", "rounds": ["r1"]}, {"text": "b", "rounds": "2"}, {"text": "c", "rounds": ["r7"]}]}
    rec = write_session(FakeChat(lambda m, mt, role: reply(**obj)), "d", TEXTS)
    assert {e["name"]: e["rounds"] for e in rec["skeleton"]} == {"Maria": [1, 2], "Cafe": [2]}
    assert [n["rounds"] for n in rec["notes"]] == [[1], [2], []]
    assert rec["usage"]["names_dropped"] == 1 and rec["usage"]["notes_without_rounds"] == 1
    assert rec["usage"]["empty_record"] == 0


def test_empty_record_counter_and_summary():
    replies = {"d1": reply(skeleton=[{"name": "Maria", "rounds": [9]}], notes=[{"text": "n", "rounds": []}])}
    chat = FakeChat(lambda m, mt, role: replies.get(m[1]["content"].split("\n")[0].split(": ")[1], "garbage"))
    summary = {}
    recs = process_sessions(chat, [("d1", ["a"]), ("d2", ["b"])], summary=summary)
    assert recs[session_key("d2", ["b"])]["usage"]["empty_record"] == 1
    assert summary["n_records"] == 2 and summary["empty_records"] == 1 and summary["empty_record_share"] == 0.5
    assert summary["names_dropped"] == 1 and summary["notes_without_rounds"] == 1
    assert summary["calls"] == 3 and summary["reasked"] == 1 and summary["parse_errors"] == 2


def test_session_key_is_sha256_of_json_dumps():
    texts = ["caf\u00e9 \"q\"\nline", "b"]
    want = hashlib.sha256(json.dumps(["2023/05/02", texts], ensure_ascii=False).encode("utf-8")).hexdigest()
    assert session_key("2023/05/02", texts) == want
    assert session_key("d", ["a\nb"]) != session_key("d", ["a", "b"])


def test_speaker_labels_are_removed_before_lexical_extraction():
    text = "User: I met Maria Lopez today.\nAssistant: so great.\nUser:no space"
    assert strip_speakers(text) == "I met Maria Lopez today.\nso great.\nno space"
    ks = lexical_skeleton(text)
    assert "user" not in ks and "assistant" not in ks and "maria lopez" in ks


def test_prompt_asks_notes_first_and_caps_skeleton():
    assert WRITE_SYSTEM.index('"notes"') < WRITE_SYSTEM.index('"skeleton"')
    assert WRITE_SYSTEM.index('{"notes"') < WRITE_SYSTEM.index('"skeleton": [{"name"')
    assert "at most 25" in WRITE_SYSTEM and "single line" in WRITE_SYSTEM


def test_reply_cut_inside_the_skeleton_keeps_all_notes():
    cut = ('{"notes": [{"text": "one", "rounds": [1]}, {"text": "two", "rounds": [2]}, {"text": "three", "rounds": [1, 2]}], '
           '"skeleton": [{"name": "Maria", "rounds": [1]}, {"name": "Ru')
    chat = FakeChat(lambda m, mt, role: cut)
    rec = write_session(chat, "d", TEXTS)
    assert len(chat.calls) == 1 and rec["usage"]["reasked"] == 0
    assert [n["text"] for n in rec["notes"]] == ["one", "two", "three"]
    assert [e["name"] for e in rec["skeleton"]] == ["Maria"]
