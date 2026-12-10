"""Scorecard drivers and summary: fakes only (FakeChat, HashEmbedder), no endpoint, no network."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from opmem.embed import HashEmbedder
from opmem.llm import ChatResult, FakeChat
from tests.opmem.lib_helpers import fake_fn
from evaluation.scorecard import common as C
from evaluation.scorecard import drive_host, drive_package, drive_rag
from evaluation.scorecard import summarize as S

PRICES = {"library": {"input_per_mtok": 1000.0, "output_per_mtok": 2000.0},
          "host": {"input_per_mtok": 1000.0, "output_per_mtok": 2000.0}}


def lme_item(i: int, n_sessions: int = 3) -> dict:
    origins = [{"oid": k, "sid": f"S{k + 1}", "date": f"2023/05/{20 + k} (Sat) 10:00",
                "text": f"User: I like Gardening{k} and Zeppelins\nAssistant: Noted {k}"} for k in range(n_sessions)]
    return {"item_id": f"q{i}", "bench": "longmemeval", "qtype": "single-session-user", "question": "What do I like?",
            "question_date": "2023/06/01 (Thu) 10:00", "answer": "Gardening0", "abstention": i == 9, "origins": origins}


def locomo_items() -> list[dict]:
    origins = [{"oid": k, "sid": f"S{k + 1}", "date": "1:56 pm on 8 May, 2023",
                "text": f"Caroline: I run marathons number {k}\nMelanie: Wow {k}"} for k in range(2)]
    return [{"item_id": f"conv-1-q{j}", "bench": "locomo", "qtype": "cat1", "question": "What does Caroline do?",
             "question_date": "1:56 pm on 8 May, 2023", "answer": "runs", "abstention": False, "origins": origins,
             "conv_id": "conv-1"} for j in range(2)]


def prices_file(tmp_path):
    p = tmp_path / "prices.json"
    p.write_text(json.dumps(PRICES))
    return str(p)


def args(tmp_path, name="rows.jsonl", cap="100", extra=()):
    return ["--out", str(tmp_path / name), "--max-usd", cap, "--prices", prices_file(tmp_path),
            "--calls-log", str(tmp_path / (name + ".calls")), *extra]


def rows_of(path):
    return C.read_jsonl(path)


def test_package_rows_write_stats_and_storage(tmp_path):
    chat = FakeChat(fake_fn)
    st = drive_package.main(args(tmp_path), inner_chat=chat, embedder=HashEmbedder(), items=[lme_item(1)])
    (row,) = rows_of(tmp_path / "rows.jsonl")
    for k in ("bench", "item_id", "qtype", "abstention", "prediction", "latency_s", "n_calls", "tokens_in", "tokens_out",
              "usd", "design", "config", "usd_source"):
        assert k in row
    assert row["design"] == "FAST-B" and row["config"] == "fast" == row["config_expected"]
    assert row["n_calls"] >= 1 and row["usd"] > 0 and row["usd_source"] == "list" and row["latency_s"] >= 0
    w = row["write"]
    assert w["sessions"] == 3 and w["calls"] == 3 and len(w["per_session"]) == 3 and w["rounds_exact"]
    assert w["storage_bytes"] > 0 and w["storage_bytes_per_1k_tokens"] > 0 and w["failed_sessions"] == 0
    assert st["stopped_by_cap"] is False and st["spent_usd"] > 0
    # no message text anywhere in the per-call records
    assert all(set(c) <= {"role", "tokens_in", "tokens_out", "usd", "usd_source", "cached"} for c in row["calls"])


def test_ask_modes_run(tmp_path):
    for mode, cfg in (("fast-max", "fast-max"), ("deep", "deep")):
        drive_package.main(args(tmp_path, f"{mode}.jsonl", extra=["--mode", mode]), inner_chat=FakeChat(fake_fn),
                           embedder=HashEmbedder(), items=[lme_item(1)])
        (row,) = rows_of(tmp_path / f"{mode}.jsonl")
        assert row["config"] == cfg == row["config_expected"] and "error" not in row


def test_lexical_fallback_uses_no_model_for_writes(tmp_path):
    drive_package.main(args(tmp_path, extra=["--no-write-model"]), inner_chat=FakeChat(fake_fn),
                       embedder=HashEmbedder(), items=[lme_item(1)])
    (row,) = rows_of(tmp_path / "rows.jsonl")
    assert row["design"] == "FAST-B-lex" and row["config"] == "fast-lex"
    assert row["write"]["calls"] == 0 and row["write"]["notes"] == 0 and row["n_calls"] >= 1


def test_locomo_conversation_written_once(tmp_path):
    chat = FakeChat(fake_fn)
    drive_package.main(args(tmp_path, extra=["--bench", "locomo"]), inner_chat=chat, embedder=HashEmbedder(),
                       items=locomo_items())
    rows = rows_of(tmp_path / "rows.jsonl")
    assert len(rows) == 2 and rows[0]["write"]["sessions"] == 2 and rows[1]["write"] is None
    assert sum(1 for _, _, role in chat.calls if role == "write") == 2 and rows[0]["write"]["rounds_exact"]


def test_spend_cap_reserves_worst_case_and_makes_no_call_past_it(tmp_path):
    chat = FakeChat(fake_fn)
    st = drive_package.main(args(tmp_path, cap="0.0000001"), inner_chat=chat, embedder=HashEmbedder(),
                            items=[lme_item(1), lme_item(2)])
    assert st["stopped_by_cap"] is True and rows_of(tmp_path / "rows.jsonl") == []
    assert chat.calls == []              # the first call's worst case already passed the cap: nothing was sent


def test_cap_persists_across_resumes(tmp_path):
    drive_package.main(args(tmp_path), inner_chat=FakeChat(fake_fn), embedder=HashEmbedder(), items=[lme_item(1)])
    spent = max(C.rows_spent(tmp_path / "rows.jsonl"), C.calls_spent(tmp_path / "rows.jsonl.calls"))
    assert spent > 0 and C.calls_spent(tmp_path / "rows.jsonl.calls") == pytest.approx(
        sum(r["usd"] + r["write"]["usd"] for r in rows_of(tmp_path / "rows.jsonl")))
    chat = FakeChat(fake_fn)
    st = drive_package.main(args(tmp_path, cap=str(spent)), inner_chat=chat, embedder=HashEmbedder(),
                            items=[lme_item(1), lme_item(2)])
    assert st["stopped_by_cap"] and st["spent_at_start_usd"] == pytest.approx(spent) and chat.calls == []
    # the calls log alone also restores the spend (rows file deleted)
    (tmp_path / "rows.jsonl").unlink()
    st = drive_package.main(args(tmp_path, cap=str(spent)), inner_chat=FakeChat(fake_fn), embedder=HashEmbedder(),
                            items=[lme_item(2)])
    assert st["stopped_by_cap"] and st["spent_at_start_usd"] == pytest.approx(spent)


def test_failed_call_is_charged_its_reservation_and_logged(tmp_path):
    def boom(messages, max_tokens, role):
        raise ValueError("x")
    drive_package.main(args(tmp_path), inner_chat=FakeChat(boom), embedder=HashEmbedder(), items=[lme_item(1)])
    recs = C.read_jsonl(tmp_path / "rows.jsonl.calls")
    done = [r for r in recs if r["state"] == "done"]
    assert done and all(r["usd_source"] == "reserved" and r["usd"] > 0 and r["error"] == "ValueError" for r in done)
    assert C.calls_spent(tmp_path / "rows.jsonl.calls") == pytest.approx(sum(r["usd"] for r in done))


def test_write_failed_gives_error_rows(tmp_path):
    def no_write(messages, max_tokens, role):
        if role == "write":
            raise ValueError("x")
        return fake_fn(messages, max_tokens, role)
    drive_package.main(args(tmp_path), inner_chat=FakeChat(no_write), embedder=HashEmbedder(), items=[lme_item(1)])
    (row,) = rows_of(tmp_path / "rows.jsonl")
    assert row["status"] == "error" and row["reason"] == "write_failed" and row["write"]["failed_sessions"] > 0
    assert "_retry" in [p["session"] for p in row["write"]["per_session"]]


def test_mode_fallback_gives_error_row(tmp_path, monkeypatch):
    from opmem import Memory
    real = Memory.ask
    monkeypatch.setattr(Memory, "ask", lambda self, *a, **k: {**real(self, *a, **k), "config": "fast-lex",
                                                              "design": "FAST-B-lex"})
    drive_package.main(args(tmp_path), inner_chat=FakeChat(fake_fn), embedder=HashEmbedder(), items=[lme_item(1)])
    (row,) = rows_of(tmp_path / "rows.jsonl")
    assert row["status"] == "error" and row["reason"] == "mode_fallback" and row["prediction"]


def test_rows_record_concurrency_model_bench(tmp_path):
    drive_package.main(args(tmp_path, extra=["--model", "m1", "--concurrency", "2"]), inner_chat=FakeChat(fake_fn),
                       embedder=HashEmbedder(), items=[lme_item(1), lme_item(2)])
    rows = rows_of(tmp_path / "rows.jsonl")
    assert {(r["concurrency"], r["model"], r["bench"]) for r in rows} == {(2, "m1", "longmemeval")}


def test_resume_skips_done_items(tmp_path):
    chat = FakeChat(fake_fn)
    drive_package.main(args(tmp_path), inner_chat=chat, embedder=HashEmbedder(), items=[lme_item(1)])
    n = len(chat.calls)
    st = drive_package.main(args(tmp_path), inner_chat=chat, embedder=HashEmbedder(), items=[lme_item(1), lme_item(2)])
    assert st["groups_skipped"] == 1 and st["groups_run"] == 1 and len(chat.calls) > n
    assert sorted(r["item_id"] for r in rows_of(tmp_path / "rows.jsonl")) == ["q1", "q2"]


def test_error_row_is_retried_on_resume(tmp_path, monkeypatch):
    from opmem import Memory
    real = Memory.ask

    def boom(self, *a, **k):
        raise ValueError("x")
    monkeypatch.setattr(Memory, "ask", boom)
    st = drive_package.main(args(tmp_path), inner_chat=FakeChat(fake_fn), embedder=HashEmbedder(), items=[lme_item(1)])
    rows = rows_of(tmp_path / "rows.jsonl")
    assert len(rows) == 1 and rows[0]["error"] == "ValueError" and rows[0]["status"] == "error" and st["errors"] == 1
    monkeypatch.setattr(Memory, "ask", real)
    st2 = drive_package.main(args(tmp_path), inner_chat=FakeChat(fake_fn), embedder=HashEmbedder(), items=[lme_item(1)])
    assert st2["groups_skipped"] == 0 and st2["errors"] == 0


def test_rag_rows(tmp_path):
    drive_rag.main(args(tmp_path), inner_chat=FakeChat(fake_fn), embedder=HashEmbedder(), items=[lme_item(1)])
    (row,) = rows_of(tmp_path / "rows.jsonl")
    assert row["design"] == "RAG" and row["n_calls"] == 1 and row["write"]["calls"] == 0 and row["usd"] > 0


def host_fn(messages, max_tokens, role):
    if role == "host_notes":
        return '```json\n{"notes": ["The user likes gardening and zeppelins."], "names": ["Zeppelins"]}\n```'
    return "Gardening and zeppelins."


def test_host_driver_makes_no_library_model_calls(tmp_path):
    host = FakeChat(host_fn)
    drive_host.main(args(tmp_path, extra=["--host-model", "m"]), host_chat=host, embedder=HashEmbedder(),
                    items=[lme_item(1)])
    (row,) = rows_of(tmp_path / "rows.jsonl")
    assert "error" not in row and row["library_model_calls"] == 0
    assert row["library_model_calls"] == 0 and row["concurrency"] == 1
    assert row["design"] == "host-recall" and row["n_calls"] == 1 and row["prediction"].startswith("Gardening")
    assert row["write"]["calls"] == 3 and row["write"]["sessions"] == 3
    assert row["recall_tokens_chars4"] > 0 and row["recall_tokens_host"] > 0
    assert {r for _, _, r in host.calls} == {"host_notes", "host_answer"}
    assert row["notes_limit"] == 30


def test_host_driver_passes_its_notes_limit_to_recall(tmp_path, monkeypatch):
    seen = []
    from mcp.client import Client
    real = Client.call_tool

    async def spy(self, name, arguments=None, *a, **k):
        if name == "recall":
            seen.append(arguments["notes_limit"])
        return await real(self, name, arguments, *a, **k)
    monkeypatch.setattr(Client, "call_tool", spy)
    drive_host.main(args(tmp_path, extra=["--host-model", "m", "--notes-limit", "10"]), host_chat=FakeChat(host_fn),
                    embedder=HashEmbedder(), items=[lme_item(1)])
    (row,) = rows_of(tmp_path / "rows.jsonl")
    assert seen == [10] and row["notes_limit"] == 10
    with pytest.raises(SystemExit):
        drive_host.main(args(tmp_path, extra=["--host-model", "m", "--notes-limit", "31"]), host_chat=FakeChat(host_fn),
                        embedder=HashEmbedder(), items=[lme_item(1)])


def test_wrapper_prefers_reported_cost_and_logs_no_text():
    class Reported:
        def chat(self, messages, max_tokens, *, role=""):
            return SimpleNamespace(text="SECRET REPLY", tokens_in=100, tokens_out=10, t_start=0.0, t_end=1.0,
                                   cached=False, cost=0.5)
    tr = C.SpendTracker(10.0)
    w = C.LoggedChat(Reported(), tr, C.Price(1000, 1000))
    w.chat([{"role": "user", "content": "SECRET PROMPT"}], 5, role="answer")
    u = w.since(0)
    assert u["usd"] == 0.5 and u["usd_source"] == "reported" and tr.spent == 0.5
    assert "SECRET" not in json.dumps(w.calls)
    w2 = C.LoggedChat(Reported(), C.SpendTracker(0.4), C.Price())
    w2.chat([], 1)                                  # spend 0.5 reaches the 0.4 cap
    with pytest.raises(C.SpendCapReached):
        w2.chat([], 1)


def test_settings_reach_the_request_body_and_nothing_credential_like(tmp_path, monkeypatch):
    import httpx
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5, "cost": 0.0123}})
    monkeypatch.setenv("SC_TEST_KEY", "sk-test-value")
    settings = Path(C.__file__).parent / "settings_openrouter.json"
    chat = C.make_inner_chat("http://example.test/v1", "m", "SC_TEST_KEY", str(settings),
                             http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    r = chat.chat([{"role": "user", "content": "hello"}], 7)
    body = seen["body"]
    assert body["provider"] == {"order": ["cohere/fp8"], "allow_fallbacks": False}
    assert body["reasoning"] == {"enabled": False} and body["usage"] == {"include": True}
    assert body["model"] == "m" and body["max_tokens"] == 7 and body["temperature"] == 0.0
    assert r.cost == pytest.approx(0.0123)
    bad = ("auth", "key", "token", "secret", "password", "header")

    def keys(x):
        return [k for k, v in x.items()] + [kk for v in x.values() if isinstance(v, dict) for kk in keys(v)]
    assert not [k for k in keys({k: body[k] for k in ('provider', 'reasoning', 'usage')}) if any(b in k.lower().replace("_", "") for b in bad)]
    assert "sk-test-value" not in json.dumps(body) and seen["auth"] == "Bearer sk-test-value"
    host = Path(C.__file__).parent / "settings_openrouter_host.json"
    assert json.loads(host.read_text()) == {"usage": {"include": True}}


def test_dates_and_messages_round_trip():
    assert C.parse_session_date("2023/05/20 (Sat) 02:21").hour == 2
    assert C.parse_session_date("1:56 pm on 8 May, 2023").hour == 13
    msgs, ok = C.session_messages("longmemeval", lme_item(1)["origins"])
    assert ok and msgs[0]["role"] == "user"


# ------------------------------------------------------------------ summarize
def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def make_rows(n=20, acc=0.5, abst=False, bench="longmemeval", usd=0.01, lat0=1.0, with_write=True):
    rows = []
    for i in range(n):
        r = {"bench": bench, "item_id": f"q{i}", "qtype": "t", "abstention": abst, "question": "Q?", "gold": "g",
             "prediction": "p", "latency_s": lat0 + i, "n_calls": 2, "tokens_in": 1000, "tokens_out": 10, "usd": usd,
             "design": "d", "config": "c", "label": i < n * acc, "concurrency": 1, "model": "mdl",
             "conv_id": f"c{i // 5}" if bench == "locomo" else None}
        r["write"] = ({"sessions": 4, "calls": 8, "usd": 0.04, "history_tokens": 2000.0, "storage_bytes": 2_000_000}
                      if with_write and (i % 5 == 0 if bench == "locomo" else i == 0) else None)
        rows.append(r)
    return rows


def test_export_judge_format(tmp_path):
    write(tmp_path / "r.jsonl", make_rows(2) + [{"bench": "locomo", "item_id": "z", "qtype": "cat1", "abstention": False,
                                                   "question": "Q", "gold": "g", "prediction": "", "error": "X"}])
    S.export_judge(tmp_path / "r.jsonl", tmp_path / "j.jsonl")
    recs = [json.loads(x) for x in (tmp_path / "j.jsonl").read_text().splitlines()]
    assert set(recs[0]) == {"id", "bench", "qtype", "abstention", "question", "answer", "prediction", "status"}
    assert [r["status"] for r in recs] == ["ok", "ok", "error"] and recs[0]["answer"] == "g"


def test_bootstrap_and_paired_diff_math():
    a = {f"i{k}": k < 60 for k in range(100)}
    b = {f"i{k}": k < 50 for k in range(100)}
    d = S.paired_diff(a, b)
    assert d["n"] == 100 and d["diff"] == pytest.approx(10.0) and d["lo"] <= 10.0 <= d["hi"]
    lo, hi = S.bootstrap_ci(__import__("numpy").array([100.0] * 10 + [0.0] * 10))
    assert (lo, hi) == S.bootstrap_ci(__import__("numpy").array([100.0] * 10 + [0.0] * 10)) and lo < 50 < hi
    assert S.paired_diff({}, {})["diff"] is None


def manifest(tmp_path, files):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"files": files}))
    return S.load_manifest(p)


def test_table_every_mode_renders_with_sources_and_no_borrowing(tmp_path):
    lme = write(tmp_path / "lme.jsonl", make_rows(20, 0.6, usd=0.01))
    lme_abs = write(tmp_path / "abs.jsonl", make_rows(10, 0.5, abst=True))
    loc = write(tmp_path / "loc.jsonl", make_rows(10, 0.7, bench="locomo"))
    mf = manifest(tmp_path, [
        {"rows": lme, "mode": "fast", "bench": "lme", "source": "package scorecard r1"},
        {"rows": lme_abs, "mode": "fast", "bench": "lme", "source": "package scorecard r1 abs"},
        {"rows": loc, "mode": "fast", "bench": "locomo", "source": "package scorecard r1"},
        {"rows": loc, "mode": "mem0", "bench": "locomo", "source": "Run D"}])
    rel = S.build_release(mf)
    assert set(rel) == {m for m, _ in S.MODES}
    assert rel["fast"]["acc_lme"]["source"] == "package scorecard r1 | lme | mdl"
    assert rel["fast"]["acc_lme"]["value"].startswith("60.0%") and "12/20" in rel["fast"]["acc_lme"]["value"]
    assert rel["fast"]["acc_locomo"]["value"].startswith("70.0%")
    assert rel["fast"]["usd_save_locomo"]["value"].startswith("0.0800 (2 conversations)")
    assert rel["mem0"]["acc_locomo"]["source"] == "Run D | locomo | mdl"
    # nothing of mem0's or fast's reaches another mode
    for m in ("fast-max", "deep", "fast-lex", "recall-only", "rag"):
        assert all(c["value"] == S.NOT_MEASURED and c["source"] == S.NOT_MEASURED for c in rel[m].values())
    assert rel["mem0"]["acc_lme"]["value"] == S.NOT_MEASURED and rel["mem0"]["acc_beam"]["value"] == S.NOT_MEASURED
    md = S.render(S.merge(None, "alpha-2", rel))
    for _, name in S.MODES:
        assert f"| {name} |" in md
    assert "[package scorecard r1 | lme | mdl; alpha-2]" in md and "not measured" in md and "[Run D | locomo" in md


def test_merge_keeps_old_cells_and_releases(tmp_path):
    lme = write(tmp_path / "lme.jsonl", make_rows(20, 0.6))
    loc = write(tmp_path / "loc.jsonl", make_rows(10, 0.7, bench="locomo"))
    r1 = S.merge(None, "alpha-2", S.build_release(manifest(
        tmp_path, [{"rows": lme, "mode": "fast", "bench": "lme", "source": "run A"}])))
    r2 = S.merge(r1, "alpha-3", S.build_release(manifest(
        tmp_path, [{"rows": loc, "mode": "fast", "bench": "locomo", "source": "run B"}])))
    assert r2["releases"] == ["alpha-2", "alpha-3"]
    assert r2["data"]["alpha-2"]["fast"]["acc_lme"]["source"].startswith("run A")          # earlier release untouched
    assert r2["data"]["alpha-3"]["fast"]["acc_lme"]["value"] == S.NOT_MEASURED
    md = S.render(r2)
    assert "## Release alpha-3" in md and "## Release alpha-2" in md
    cur = md.split("## Release alpha-3")[0]
    assert "alpha-2]" in cur and "alpha-3]" in cur and "run A" in cur and "run B" in cur              # current table keeps both
    # a same-release re-run adds cells without dropping those it did not re-measure
    r3 = S.merge(r2, "alpha-3", S.build_release(manifest(
        tmp_path, [{"rows": lme, "mode": "fast", "bench": "lme", "source": "run C"}])))
    assert r3["data"]["alpha-3"]["fast"]["acc_locomo"]["source"].startswith("run B")
    assert r3["data"]["alpha-3"]["fast"]["acc_lme"]["source"].startswith("run C")


def test_table_cli_with_existing(tmp_path):
    lme = write(tmp_path / "lme.jsonl", make_rows(20, 0.6))
    (tmp_path / "m.json").write_text(json.dumps({"files": [{"rows": "lme.jsonl", "mode": "rag", "bench": "lme",
                                                               "source": "package scorecard x"}]}))
    out = ["--manifest", str(tmp_path / "m.json"), "--out-md", str(tmp_path / "s.md"), "--out-json", str(tmp_path / "s.json")]
    S.main(["table", "--release", "r1", *out])
    S.main(["table", "--release", "r2", "--existing", str(tmp_path / "s.json"), *out])
    state = json.loads((tmp_path / "s.json").read_text())
    assert state["releases"] == ["r1", "r2"] and state["data"]["r1"]["rag"]["acc_lme"]["value"].startswith("60.0%")


def test_read_ids_formats(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"source": "x", "ids": ["a", "b"]}, indent=1))
    (tmp_path / "b.txt").write_text("a\nb\n")
    (tmp_path / "c.json").write_text('["a", "b"]')
    assert all(C.read_ids(tmp_path / f) == ["a", "b"] for f in ("a.json", "b.txt", "c.json"))


def test_accuracy_counts_errors_and_unlabelled_as_wrong_and_shows_n(tmp_path):
    rows = make_rows(10, 1.0)
    rows[0]["error"] = "write_failed"
    rows[1]["status"] = "error"
    del rows[2]["label"]
    cells = S.entry_cells("lme", rows, "src")
    assert cells["acc_lme"]["value"].startswith("70.0% (CI") and "7/10" in cells["acc_lme"]["value"]
    assert "n_errors=2" in cells["acc_lme"]["value"] and "unjudged=1" in cells["acc_lme"]["value"]


def test_lme_accuracy_includes_abstention_items_and_abstention_is_its_own_column():
    rows = make_rows(10, 1.0)
    for r in rows[:4]:
        r["abstention"], r["label"] = True, False
    c = S.entry_cells("lme", rows, "src")
    assert "6/10" in c["acc_lme"]["value"] and c["acc_abs"]["value"].startswith("0.0% (CI 0.0-0.0, 0/4")


def test_latency_uses_only_concurrency_one_rows_and_tags_name_bench_and_model():
    rows = make_rows(10, 1.0, lat0=1.0)
    for r in rows[5:]:
        r["concurrency"], r["latency_s"] = 4, 1000.0
    c = S.entry_cells("lme", rows, "src")
    assert float(c["lat_p95"]["value"]) < 6 and c["lat_p50"]["source"] == "src | lme | mdl"
    for r in rows:
        r["concurrency"] = 4
    assert "lat_p50" not in S.entry_cells("lme", rows, "src")


def test_one_write_record_per_conversation_last_wins(tmp_path):
    rows = make_rows(10, 1.0, bench="locomo")
    rows[1]["write"] = {"sessions": 4, "calls": 8, "usd": 0.5, "history_tokens": 2000.0, "storage_bytes": 1}
    rows[1]["conv_id"] = rows[0]["conv_id"]                 # a later write record of the same conversation replaces
    c = S.entry_cells("locomo", rows, "src")
    assert c["usd_save_locomo"]["value"].startswith("0.5400 (2 conversations)")


def test_mcnemar_exact_and_diff_cli_output(tmp_path, capsys):
    a = {f"i{k}": k < 9 for k in range(12)}
    b = {f"i{k}": False for k in range(12)}
    m = S.mcnemar_exact(a, b)
    assert m == {"a_only": 9, "ref_only": 0, "p_exact": pytest.approx(2 / 512)}
    for name, lab in (("a", a), ("b", b)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps({"id": k, "label": v}) + "\n" for k, v in lab.items()))
    S.main(["diff", "--judged", str(tmp_path / "a.jsonl"), "--ref-judged", str(tmp_path / "b.jsonl")])
    assert json.loads(capsys.readouterr().out)["mcnemar"]["a_only"] == 9


def test_library_model_sentinel_counts_and_refuses():
    lib = drive_host.NoLibraryModel()
    with pytest.raises(C.DriverError):
        lib.chat([], 1)
    assert lib.calls == 1
