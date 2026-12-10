import numpy as np
import pytest

from opmem.embed import HashEmbedder, text_key
from opmem.index import ItemIndex
from opmem.itemview import NOTES_HEADER, ItemView, item_sessions
from opmem.writetime import WRITE_PROMPT_VERSION, session_key

SESSIONS = [
    ("2023/05/01", ["I bought a Zorblax today at the market.", "The Zorblax costs 40 dollars."]),
    ("2023/05/02", ["Weather is nice in Lisbon.", "Lisbon trip planning for summer."]),
    ("2023/05/03", ["My cat Mittens sleeps a lot.", "Mittens ate fish."]),
    ("2023/05/04", ["I returned the Zorblax to Quentin Store.", "Quentin Store gave a refund of 40 dollars."]),
]


def make_item(sessions=SESSIONS, question="What did I buy at the market?"):
    origins = []
    for k, (date, texts) in enumerate(sessions):
        for t in texts:
            origins.append({"oid": len(origins), "sid": f"S{k + 1}", "date": date, "text": t})
    return {"item_id": "q", "bench": "longmemeval", "qtype": "x", "question": question, "question_date": "2023/06/01",
            "answer": "a", "abstention": False, "origins": origins, "gold_sids": []}


def make_records(item, notes=None, skeleton=None):
    """notes / skeleton: {sid: [...]} in the record format (local round numbers)."""
    recs = {}
    for s in item_sessions(item):
        recs[s["key"]] = {"key": s["key"], "prompt_version": WRITE_PROMPT_VERSION, "usage": {},
                          "skeleton": (skeleton or {}).get(s["sid"], []), "notes": (notes or {}).get(s["sid"], [])}
    return recs


def test_round_index_is_the_pilots_index():
    item = make_item()
    recs = make_records(item, notes={"S1": [{"text": "Bought a Zorblax at the market.", "rounds": [1]}]})
    emb = HashEmbedder()
    for notes in (True, False):
        view = ItemView.build(item, recs, emb, "model", notes=notes)
        ref = ItemIndex.from_item(item, emb)
        for q in ("What did I buy at the market?", "Lisbon", "cat Mittens fish"):
            assert view.round_ix.hybrid(q) == ref.hybrid(q)
        assert view.round_ix.texts == ref.texts and np.allclose(view.round_ix.emb, ref.emb)


def test_unit_order_without_notes_equals_hybrid():
    item = make_item()
    view = ItemView.build(item, make_records(item), HashEmbedder(), "model", notes=False)
    q = item["question"]
    assert not view.notes_on and view.unit_ix is view.round_ix
    assert view.retrieve(q).unit_order == view.round_ix.hybrid(q)
    assert np.allclose(view.retrieve(q).round_scores.max(), 1.0)       # best unit scores 1 (min-max, /2 of 2)


def test_note_hits_score_and_expand_to_cited_rounds():
    item = make_item()
    notes = {"S3": [{"text": "Bought a Zorblax at the market for forty dollars.", "rounds": [2]},
                    {"text": "Pet cat info", "rounds": []}]}
    view = ItemView.build(item, make_records(item, notes=notes), HashEmbedder(), "model")
    assert view.notes_on and len(view.notes) == 2
    assert view.notes[0].rounds == [5] and view.notes[0].sid == "S3"       # local round 2 of S3 -> global 5
    ret = view.retrieve(item["question"])
    n = view.n_rounds
    assert ret.unit_order.index(n) < 3                                     # the matching note ranks high
    base = ItemView.build(item, make_records(item), HashEmbedder(), "model", notes=False).retrieve(item["question"])
    assert ret.round_scores[5] > base.round_scores[5]                     # the note raises the cited round's score
    cands = view.candidate_rounds(ret, 4)
    assert 5 in cands and len(cands) == len(set(cands)) == 4


def test_note_without_rounds_stands_for_top_two_rounds_of_its_session():
    item = make_item()
    notes = {"S4": [{"text": "Quentin Store refund happened", "rounds": []}]}
    view = ItemView.build(item, make_records(item, notes=notes), HashEmbedder(), "model")
    ret = view.retrieve("Quentin Store refund")
    assert ret.note_rounds[0] == [6, 7]
    ret2 = view.retrieve("Quentin Store refund")
    assert ret2.note_rounds == ret.note_rounds
    # both of the session's rounds are candidates when the note hits
    assert set(view.unit_rounds(ret, view.n_rounds)) == {6, 7}


def test_shared_session_maps_to_different_global_ids_in_two_items():
    shared = ("2023/05/09", ["Kayak trip with Dana.", "We saw an otter."])
    other = ("2023/05/10", ["Filler talk one.", "Filler talk two."])
    item1, item2 = make_item([shared, other]), make_item([other, shared])
    k = item_sessions(item1)[0]["key"]
    assert k == session_key(*shared) == item_sessions(item2)[1]["key"]
    rec = {"key": k, "prompt_version": WRITE_PROMPT_VERSION, "skeleton": [{"name": "Dana", "rounds": [1]}], "notes": [{"text": "Kayaked with Dana.", "rounds": [2]}]}
    recs = {**make_records(item1), **make_records(item2), k: rec}
    v1 = ItemView.build(item1, recs, HashEmbedder(), "model")
    v2 = ItemView.build(item2, recs, HashEmbedder(), "model")
    assert v1.notes[0].rounds == [1] and v2.notes[0].rounds == [3]
    assert v1.entity_index["dana"] == [0] and v2.entity_index["dana"] == [2]


def test_skeleton_merges_lexical_and_model_names():
    item = make_item()
    sk = {"S3": [{"name": "the grey cat", "rounds": [1, 2]}]}
    vm = ItemView.build(item, make_records(item, skeleton=sk), HashEmbedder(), "model", notes=False)
    vl = ItemView.build(item, None, HashEmbedder(), "lex")
    assert vm.entity_index["the grey cat"] == [4, 5] and "the grey cat" not in vl.entity_index
    assert "zorblax" in vl.entity_index and set(vl.entity_index["zorblax"]) == {0, 1, 6}
    assert set(vl.entity_index["zorblax"]) <= set(vm.entity_index["zorblax"])       # model view keeps every lexical key
    assert vl.mode == "lex" and not vl.notes_on and vl.notes == []
    assert vl.entity_index["quentin store"] == [6, 7]


def test_lex_ignores_notes_flag_and_records():
    item = make_item()
    view = ItemView.build(item, make_records(item, notes={"S1": [{"text": "n", "rounds": [1]}]}), HashEmbedder(), "lex", notes=True)
    assert view.notes == [] and view.unit_ix is view.round_ix


def test_missing_write_record_is_an_error():
    item = make_item()
    with pytest.raises(ValueError, match="no write-time record"):
        ItemView.build(item, {}, HashEmbedder(), "model")


def test_precomputed_embeddings_by_text_hash_and_needed_texts():
    item = make_item()
    recs = make_records(item, notes={"S1": [{"text": "Bought a Zorblax.", "rounds": [1]}]})
    need = ItemView.needed_texts(item, recs, "model", True)
    assert len(need) == len(set(need)) == 8 + 1 and need[-1] == "Bought a Zorblax."
    assert ItemView.needed_texts(item, recs, "model", False) == need[:-1]
    assert ItemView.needed_texts(item, None, "lex", True) == need[:-1]
    emb = HashEmbedder()
    pre = {text_key(t): v for t, v in zip(need, emb.embed_docs(need))}

    class NoDocs(HashEmbedder):
        def embed_docs(self, texts):
            raise AssertionError("embed_docs must not be called")
    fast = ItemView.build(item, recs, NoDocs(), "model", doc_emb=pre)
    slow = ItemView.build(item, recs, emb, "model")
    q = item["question"]
    assert fast.retrieve(q).unit_order == slow.retrieve(q).unit_order
    part = {k: v for k, v in list(pre.items())[:3]}
    assert ItemView.build(item, recs, emb, "model", doc_emb=part).retrieve(q).unit_order == slow.retrieve(q).unit_order


def test_expand_hops_and_fanout():
    item = make_item()
    view = ItemView.build(item, None, HashEmbedder(), "lex")
    fused = np.zeros(view.n_rounds)
    assert view.expand([], [0], fused, 1) == {0: 0, 1: 1, 6: 1}                   # shares "zorblax"
    two = view.expand([], [0], fused, 2)
    assert two[7] == 2 and set(two) == {0, 1, 6, 7}                               # "quentin store" links 6 -> 7
    assert len(view.expand(["zorblax"], [3], fused, 1, fanout_cap=2)) == 3        # seed + at most 2 new


def test_common_keys_of_seeds_are_not_followed():
    texts = [f"Everyone mentions Zorblax in line {i}" for i in range(20)]
    view = ItemView.build(make_item([("d", texts)]), None, HashEmbedder(), "lex")
    assert len(view.entity_index["zorblax"]) == 20 > max(8, 20 // 8)
    assert view.expand([], [0], np.zeros(20), 2) == {0: 0}                        # too common to follow from a seed
    assert len(view.expand(["zorblax"], [0], np.zeros(20), 1)) == 1 + 6          # but a question key is followed


def test_question_keys_rank_and_fuzzy():
    item = make_item()
    view = ItemView.build(item, None, HashEmbedder(), "lex")
    qk = view.question_keys("Did Quentin Store refund the Zorblax?")
    assert "quentin store" in qk and "zorblax" in qk
    fused = np.zeros(view.n_rounds)
    cand = view.expand(qk, [0], fused, 1)
    ranked = view.rank(cand, fused, qk)
    assert set(ranked) == set(cand) and ranked[0] in (6, 0)
    assert "quentin store" in view.fuzzy_keys("Quentin Stores") or "quentin store" in view.fuzzy_keys("the quentin store")
    assert view.fuzzy_keys("nonexistent thing") == []
    assert view.linked_rounds(["quentin store"], {6}, fused, 5) == [7]


def test_notes_for_and_format():
    item = make_item()
    notes = {"S1": [{"text": "Bought a Zorblax.", "rounds": [1]}], "S3": [{"text": "Cat named Mittens.", "rounds": [1]}]}
    view = ItemView.build(item, make_records(item, notes=notes), HashEmbedder(), "model")
    ids = view.notes_for([1, 7])
    assert ids == [0]
    assert view.format_notes(ids) == NOTES_HEADER + "\n- (S1, 2023/05/01) Bought a Zorblax."
    assert view.notes_for([0, 4]) == [0, 1] and view.format_notes([]) == ""


def test_prompt_version_mismatch_is_refused():
    item = make_item()
    recs = make_records(item)
    for r in recs.values():
        r["prompt_version"] = "write-v0"
    for mode_notes in (True, False):
        with pytest.raises(ValueError, match="prompt_version"):
            ItemView.build(item, recs, HashEmbedder(), "model", notes=mode_notes)
    ItemView.build(item, recs, HashEmbedder(), "lex")           # lex mode never reads records


def test_speaker_labels_do_not_link_rounds():
    item = make_item([("d", ["User: I bought a Zorblax.\nAssistant: ok", "User: Lisbon is nice.\nAssistant: yes"])])
    for view in (ItemView.build(item, None, HashEmbedder(), "lex"),
                 ItemView.build(item, make_records(item), HashEmbedder(), "model")):
        assert "user" not in view.entity_index and "assistant" not in view.entity_index
        assert view.entity_index["zorblax"] == [0]


def test_notes_requested_flag():
    item = make_item()
    assert ItemView.build(item, make_records(item), HashEmbedder(), "model", notes=True).notes_requested
    assert not ItemView.build(item, make_records(item), HashEmbedder(), "model", notes=False).notes_requested
    assert not ItemView.build(item, None, HashEmbedder(), "lex", notes=True).notes_requested
