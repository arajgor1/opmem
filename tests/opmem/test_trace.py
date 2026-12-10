import time

import pytest

from opmem.llm import FakeChat
from opmem.trace import Trace, union_length


def test_union_overlapping_nested_disjoint():
    assert union_length([]) == 0
    assert union_length([(0, 2), (1, 3)]) == pytest.approx(3)             # overlapping
    assert union_length([(0, 10), (2, 3), (4, 5)]) == pytest.approx(10)   # nested
    assert union_length([(0, 1), (2, 3), (5, 7)]) == pytest.approx(4)     # disjoint
    assert union_length([(5, 7), (0, 1), (6, 9), (0.5, 0.7)]) == pytest.approx(5)   # unsorted, mixed
    assert union_length([(1, 1), (3, 2)]) == 0                            # empty and reversed
    assert union_length([(0, 1), (1, 2)]) == pytest.approx(2)             # touching


def msgs(t="x"):
    return [{"role": "user", "content": t}]


def test_sequential_calls_and_accounting():
    chat = FakeChat(lambda m, mt, role: "" if role == "b" else "reply text", delay=0.01)
    tr = Trace()
    with tr.step("read"):
        tr.call(chat, msgs("aaaa" * 10), 100, "a", "read")
    with tr.step("answer"):
        tr.call(chat, msgs(), 100, "b", "answer")
    assert tr.n_model_calls == 2 and tr.model_steps_in_a_row == 2
    assert tr.n_empty == 1
    assert tr.tokens_in == 10 + 0 and tr.tokens_out == len("reply text") // 4
    assert tr.answer_gpu_s >= 0.02
    s = tr.steps_summary()
    assert [x["name"] for x in s] == ["read", "answer"]
    assert s[0]["n_calls"] == 1 and s[0]["t_end"] <= s[1]["t_start"] + 1e-6
    assert s[0]["tokens_in"] == 10


def test_parallel_is_one_round_and_union_not_sum():
    chat = FakeChat(lambda m, mt, role: role, delay=0.1)
    tr = Trace()
    t0 = time.perf_counter()
    with tr.step("read"):
        out = tr.parallel(chat, [(msgs(), 10, f"r{i}") for i in range(4)], "read")
    wall = time.perf_counter() - t0
    assert [o.text for o in out] == ["r0", "r1", "r2", "r3"]
    assert tr.n_model_calls == 4 and tr.model_steps_in_a_row == 1
    assert 0.09 <= tr.answer_gpu_s <= wall + 1e-6         # about one delay, not four
    assert sum(c.t_end - c.t_start for c in tr.calls) > 3 * 0.09
    assert tr.steps_summary()[0]["n_calls"] == 4
    assert tr.parallel(chat, [], "read") == [] and tr.model_steps_in_a_row == 1


def test_rounds_mix():
    chat = FakeChat(lambda m, mt, role: "ok")
    tr = Trace()
    tr.parallel(chat, [(msgs(), 1, "r")] * 3, "read")
    tr.call(chat, msgs(), 1, "answer", "answer")
    assert tr.model_steps_in_a_row == 2 and tr.n_model_calls == 4


def test_a_call_that_raises_is_recorded_with_its_interval_and_reraised():
    def fn(m, mt, role):
        time.sleep(0.02)
        raise RuntimeError("server down")

    tr = Trace()
    with pytest.raises(RuntimeError, match="server down"):
        with tr.step("answer"):
            tr.call(FakeChat(fn), msgs(), 10, "answer", "answer")
    assert tr.n_model_calls == 1 and tr.model_steps_in_a_row == 1
    c = tr.calls[0]
    assert c.failed and c.error == "RuntimeError" and c.tokens_in == 0 and c.tokens_out == 0 and not c.cached
    assert tr.answer_gpu_s >= 0.02 and tr.steps_summary()[0]["n_calls"] == 1


def test_a_failing_call_in_a_parallel_batch_is_recorded_beside_the_successes():
    def fn(m, mt, role):
        if role == "bad":
            raise ValueError("x")
        return "ok"

    tr = Trace()
    with pytest.raises(ValueError):
        with tr.step("read"):
            tr.parallel(FakeChat(fn, delay=0.01), [(msgs(), 1, "good"), (msgs(), 1, "bad")], "read")
    assert tr.model_steps_in_a_row == 1 and tr.n_model_calls == 2
    assert sorted(c.failed for c in tr.calls) == [False, True]
