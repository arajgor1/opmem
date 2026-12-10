"""The vendored loaders on tiny synthetic files (no benchmark text is shipped or needed)."""
import argparse
import json

import pytest

from evaluation.scorecard import common as C
from evaluation.scorecard import lme_data


def test_load_longmemeval_orders_sessions_and_hides_answer_ids(tmp_path):
    raw = [{"question_id": "q1_abs", "question_type": "single-session-user", "question": "Q?", "question_date": "2023/06/01 (Thu) 10:00",
            "answer": 3, "answer_session_ids": ["answer_x"],
            "haystack_dates": ["2023/05/21 (Sun) 10:00", "2023/05/20 (Sat) 10:00"],
            "haystack_session_ids": ["other", "answer_x"],
            "haystack_sessions": [[{"role": "user", "content": " hi "}, {"role": "assistant", "content": "yo"}],
                                  [{"role": "user", "content": "first"}]]}]
    p = tmp_path / "lme.json"
    p.write_text(json.dumps(raw))
    (it,) = lme_data.load_longmemeval(p)
    assert it["abstention"] and it["answer"] == "3" and it["gold_sids"] == ["S1"]
    assert [o["sid"] for o in it["origins"]] == ["S1", "S2"] and it["origins"][0]["text"] == "User: first"
    assert it["origins"][1]["text"] == "User: hi\nAssistant: yo"
    assert "answer_x" not in json.dumps(it["origins"])


def test_load_locomo_skips_adversarial_and_chunks_turns(tmp_path):
    turns = [{"dia_id": f"D1:{k}", "speaker": "A", "text": f"t{k}"} for k in range(5)]
    raw = [{"sample_id": "conv-1", "conversation": {"session_1": turns, "session_1_date_time": "1:56 pm on 8 May, 2023"},
            "qa": [{"question": "q0", "answer": "a", "category": 1, "evidence": ["D1:0"]},
                   {"question": "q1", "answer": "b", "category": 5}]}]
    p = tmp_path / "lo.json"
    p.write_text(json.dumps(raw))
    items = lme_data.load_locomo(p)
    assert [i["item_id"] for i in items] == ["conv-1-q0"] and len(items[0]["origins"]) == 2
    assert items[0]["gold_sids"] == ["S1"] and items[0]["conv_id"] == "conv-1"


def test_load_items_requires_data_path():
    ns = argparse.Namespace(bench="lme", data=None, ids_file=None, convs=None, limit=None)
    with pytest.raises(C.DriverError):
        C.load_items(ns)
