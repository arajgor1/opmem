"""compare.py and the judge runner, with a fake chat: no network, no key."""
import json

import pytest

from evaluation.judges import judge as J
from evaluation.judges import prompts_beam, prompts_locomo, prompts_longmemeval
from evaluation.scorecard import compare as K
from opmem.llm import FakeChat


def write_labels(path, labels):
    path.write_text("".join(json.dumps({"id": k, "label": v}) + "\n" for k, v in labels.items()), encoding="utf-8")
    return str(path)


def test_compare_paired_bootstrap_and_mcnemar(tmp_path, capsys):
    a = {f"i{k}": k < 60 for k in range(100)}
    b = {f"i{k}": k < 50 for k in range(100)}
    res = K.main([write_labels(tmp_path / "a.jsonl", a), write_labels(tmp_path / "b.jsonl", b)])
    assert json.loads(capsys.readouterr().out) == res
    assert res["n"] == 100 and res["a"] == 60 and res["b"] == 50 and res["diff"] == pytest.approx(10.0)
    assert res["lo"] < 10.0 < res["hi"] and res["lo"] > 0       # ten discordant pairs, all one way: interval above 0
    assert res["mcnemar"]["a_only"] == 10 and res["mcnemar"]["b_only"] == 0
    assert res["mcnemar"]["p_exact"] == pytest.approx(2 / 1024)
    again = K.compare(K.load_values(tmp_path / "a.jsonl"), K.load_values(tmp_path / "b.jsonl"))
    assert (again["lo"], again["hi"]) == (res["lo"], res["hi"])   # seed 0: reproducible


def test_compare_uses_common_ids_only_and_handles_empty(tmp_path):
    a = {"x": True, "y": False, "only_a": True}
    b = {"x": False, "y": False, "only_b": True}
    res = K.compare(K.load_values(write_labels(tmp_path / "a.jsonl", a)), K.load_values(write_labels(tmp_path / "b.jsonl", b)))
    assert res["n"] == 2 and res["only_in_a"] == 1 and res["only_in_b"] == 1 and res["mcnemar"] == {
        "a_only": 1, "b_only": 0, "p_exact": 1.0}
    assert K.compare({"a": 1.0}, {"b": 1.0}) == {"n": 0}


def test_mcnemar_exact_values():
    a = {f"i{k}": k < 9 for k in range(12)}
    b = {f"i{k}": False for k in range(12)}
    a, b = {k: float(v) for k, v in a.items()}, {k: float(v) for k, v in b.items()}
    assert K.mcnemar_exact(a, b) == {"a_only": 9, "b_only": 0, "p_exact": pytest.approx(2 / 512)}
    assert K.mcnemar_exact({"x": 1.0}, {"x": 1.0})["p_exact"] == 1.0


def test_compare_scores_without_labels(tmp_path):
    for n, v in (("a", 0.8), ("b", 0.6)):
        (tmp_path / f"{n}.jsonl").write_text("".join(json.dumps({"id": f"i{k}", "label": None, "score": v}) + "\n"
                                                      for k in range(10)))
    res = K.compare(K.load_values(tmp_path / "a.jsonl"), K.load_values(tmp_path / "b.jsonl"))
    assert res["diff"] == pytest.approx(20.0) and "mcnemar" not in res


# ------------------------------------------------------------------ judge
def rec(i, bench="longmemeval", **kw):
    base = {"id": i, "bench": bench, "qtype": "single-session-user", "abstention": False, "question": "Q?",
            "answer": "gold", "prediction": "pred", "status": "ok"}
    return {**base, **kw}


def write_in(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return str(path)


def test_prompts_are_the_official_text():
    assert "Answer yes or no only." in prompts_longmemeval.prompt(
        {"question": "q", "answer": "a", "prediction": "p", "qtype": "knowledge-update", "abstention": False})
    p = prompts_longmemeval.prompt({"question": "q", "answer": "a", "prediction": "p", "qtype": "x", "abstention": True})
    assert "unanswerable" in p
    assert "off-by-one" in prompts_longmemeval.prompt(
        {"question": "q", "answer": "a", "prediction": "p", "qtype": "temporal-reasoning", "abstention": False})
    assert "{question}" in prompts_locomo.ACCURACY_PROMPT and "CORRECT" in prompts_locomo.ACCURACY_PROMPT
    assert "<rubric_item>" in prompts_beam.unified_llm_judge_base_prompt and "binary classifier" in prompts_beam.EQ_SYSTEM


def test_judge_lme_writes_labels_and_skips_error_rows(tmp_path):
    chat = FakeChat(lambda m, mt, role: "Yes" if "pred-good" in m[0]["content"] else "No")
    src = write_in(tmp_path / "x.judge_in.jsonl", [rec("a", prediction="pred-good"), rec("b"), rec("c", status="error")])
    st = J.main([src, "--judge", "primary"], chat=chat)
    out = tmp_path / "x.labels.primary.jsonl"
    labs = {r["id"]: r for r in J.read_jsonl(out)}
    assert [labs[k]["label"] for k in "abc"] == [True, False, False] and labs["c"]["skipped"] == "error"
    assert st["judged"] == 3 and len(chat.calls) == 2 and chat.calls[0][1] == 10
    assert J.main([src, "--judge", "primary"], chat=chat)["judged"] == 0 and len(chat.calls) == 2     # resume: nothing redone


def test_judge_locomo_parses_json_label_and_counts_parse_errors(tmp_path):
    def fn(m, mt, role):
        return '```json\n{"label": "CORRECT"}\n```' if "good" in m[0]["content"] else "no json at all"
    src = write_in(tmp_path / "l.judge_in.jsonl", [rec("a", "locomo", prediction="good"), rec("b", "locomo")])
    J.main([src, "--judge", "cross"], chat=FakeChat(fn))
    labs = {r["id"]: r for r in J.read_jsonl(tmp_path / "l.labels.cross.jsonl")}
    assert labs["a"]["label"] is True and labs["b"]["label"] is False and labs["b"]["parse_error"] is True


def test_judge_beam_scores_rubric_items(tmp_path):
    chat = FakeChat(lambda m, mt, role: '{"score": 0.5, "reason": "x"}')
    src = write_in(tmp_path / "b.judge_in.jsonl", [rec("a", "beam", qtype="abstention", rubric=["r1", "r2"])])
    J.main([src], chat=chat)
    (r,) = J.read_jsonl(tmp_path / "b.labels.primary.jsonl")
    assert r["score"] == 0.5 and r["label"] is None and r["rubric_scores"] == [0.5, 0.5] and len(chat.calls) == 2


def test_judge_cap_and_errors_leave_items_for_the_next_run(tmp_path):
    class Costly:
        calls = 0

        def chat(self, messages, max_tokens, *, role=""):
            Costly.calls += 1
            from types import SimpleNamespace
            return SimpleNamespace(text="yes", cost=0.5)
    src = write_in(tmp_path / "c.judge_in.jsonl", [rec(str(i)) for i in range(5)])
    st = J.main([src, "--max-usd", "1.0", "--workers", "1"], chat=Costly())
    assert st["stopped_by_cap"] and st["judged"] == 2 and Costly.calls == 2 and st["spent_usd"] == pytest.approx(1.0)

    def boom(m, mt, role):
        raise ValueError("x")
    st = J.main([write_in(tmp_path / "e.judge_in.jsonl", [rec("a")])], chat=FakeChat(boom))
    assert st["errors"] == 1 and st["judged"] == 0 and not (tmp_path / "e.labels.primary.jsonl").exists()


def test_judge_cli_needs_endpoint_and_named_env_key(monkeypatch, tmp_path):
    src = write_in(tmp_path / "x.judge_in.jsonl", [rec("a")])
    monkeypatch.delenv("OPMEM_JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("OPMEM_JUDGE_MODEL", raising=False)
    with pytest.raises(SystemExit):
        J.main([src])
    monkeypatch.delenv("NO_SUCH_KEY_VAR", raising=False)
    with pytest.raises(SystemExit):
        J.main([src, "--base-url", "http://example.test/v1", "--model", "m", "--api-key-env", "NO_SUCH_KEY_VAR"])


def test_judge_settings_files_are_valid_and_credential_free():
    from pathlib import Path
    for n, prov in (("settings_primary.json", "alibaba"), ("settings_cross.json", "cohere/fp8")):
        d = json.loads((Path(J.__file__).parent / n).read_text())
        assert d["provider"]["order"] == [prov] and d["reasoning"] == {"enabled": False}
        from opmem.llm import OpenAIChat
        OpenAIChat("http://example.test/v1", "m", extra_body=d)        # opmem's own check refuses credential-like keys
