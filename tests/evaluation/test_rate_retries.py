"""Opt-in RateLimitError retries of the scorecard's chat wrapper: offline, sleep patched."""
import pytest

from evaluation.scorecard import common as C


class RateLimitError(Exception):
    pass


class Flaky:
    def __init__(self, fails, exc=RateLimitError):
        self.fails, self.exc, self.n = fails, exc, 0

    def chat(self, messages, max_tokens, *, role=""):
        from types import SimpleNamespace
        self.n += 1
        if self.n <= self.fails:
            raise self.exc("slow down")
        return SimpleNamespace(text="ok", tokens_in=10, tokens_out=1, t_start=0.0, t_end=1.0, cached=False, cost=0.01)


@pytest.fixture
def sleeps(monkeypatch):
    got = []
    monkeypatch.setattr(C, "sleep", got.append)
    return got


def wrapper(inner, cap=10.0):
    recs = []
    return C.LoggedChat(inner, C.SpendTracker(cap), C.Price(1000, 1000), sink=recs.append), recs


MSG = [{"role": "user", "content": "hi"}]


def test_retries_then_succeeds_and_logs_every_attempt(monkeypatch, sleeps):
    monkeypatch.setenv("SC_RATE_RETRIES", "3")
    w, recs = wrapper(Flaky(2))
    assert w.chat(MSG, 5).text == "ok"
    assert sleeps == [2, 4]
    pend = [r for r in recs if r["state"] == "pending"]
    done = [r for r in recs if r["state"] == "done"]
    assert len(pend) == 3 and len(done) == 3
    assert [r.get("retry") for r in done] == [None, 1, 2] and [r["error"] for r in done] == ["RateLimitError"] * 2 + [None]
    assert all(r["usd_source"] == "reserved" for r in done[:2])
    assert w.tracker.spent == pytest.approx(done[0]["usd"] + done[1]["usd"] + 0.01) and w.tracker.reserved == pytest.approx(0)


def test_unset_means_no_retry(monkeypatch, sleeps):
    monkeypatch.delenv("SC_RATE_RETRIES", raising=False)
    w, recs = wrapper(Flaky(1))
    with pytest.raises(RateLimitError):
        w.chat(MSG, 5)
    assert sleeps == [] and len([r for r in recs if r["state"] == "done"]) == 1


def test_exhausted_retries_propagate(monkeypatch, sleeps):
    monkeypatch.setenv("SC_RATE_RETRIES", "2")
    inner = Flaky(99)
    w, _ = wrapper(inner)
    with pytest.raises(RateLimitError):
        w.chat(MSG, 5)
    assert inner.n == 3 and sleeps == [2, 4]


def test_other_errors_are_not_retried(monkeypatch, sleeps):
    monkeypatch.setenv("SC_RATE_RETRIES", "5")
    inner = Flaky(99, ValueError)
    w, _ = wrapper(inner)
    with pytest.raises(ValueError):
        w.chat(MSG, 5)
    assert inner.n == 1 and sleeps == []


def test_cap_is_respected_across_retries(monkeypatch, sleeps):
    monkeypatch.setenv("SC_RATE_RETRIES", "10")
    inner = Flaky(99)
    one = C.LoggedChat(inner, C.SpendTracker(None), C.Price(1000, 1000)).reservation(MSG, 5)
    w, recs = wrapper(inner, cap=one * 2.5)
    with pytest.raises(C.SpendCapReached):
        w.chat(MSG, 5)
    assert inner.n == 2 and w.tracker.spent <= one * 2.5 and w.tracker.reserved == pytest.approx(0)


def test_backoff_is_capped(monkeypatch, sleeps):
    monkeypatch.setenv("SC_RATE_RETRIES", "7")
    w, _ = wrapper(Flaky(7))
    w.chat(MSG, 5)
    assert sleeps == [2, 4, 8, 16, 30, 30, 30]


@pytest.mark.parametrize("bad", ["abc", "-1", "1.5"])
def test_invalid_value_fails_at_startup(monkeypatch, tmp_path, bad):
    monkeypatch.setenv("SC_RATE_RETRIES", bad)
    with pytest.raises(C.DriverError):
        C.make_tracker(1.0, tmp_path / "o", tmp_path / "c")
