"""Per-question accounting: every model call, its interval, tokens and role, grouped into named steps.

`answer_gpu_s` is the length of the union of the calls' [t_start, t_end] intervals: time during which at least one
call was in flight (one GPU), so concurrent calls are not double counted. Latency is measured by the caller (wall
clock from receiving the question to the final answer text), not here.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

from .llm import ChatModel, ChatResult


def union_length(intervals: list[tuple[float, float]]) -> float:
    """Total length of the union of closed intervals (seconds). Empty and reversed intervals count as zero."""
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(iv for iv in intervals if iv[1] > iv[0]):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        total += cur_e - cur_s
    return total


@dataclass
class CallRecord:
    role: str
    step: str
    t_start: float
    t_end: float
    tokens_in: int
    tokens_out: int
    finish_reason: str | None
    empty: bool
    cached: bool
    failed: bool = False                 # the call raised: tokens are 0, the interval is what was spent waiting
    error: str | None = None             # exception type name when failed


@dataclass
class StepRecord:
    name: str
    t_start: float                 # seconds since the question started
    t_end: float = 0.0
    calls: list[CallRecord] = field(default_factory=list)


class Trace:
    """Accounting for one question. Thread-safe; the clock starts when the Trace is created."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.calls: list[CallRecord] = []
        self.steps: list[StepRecord] = []
        self.rounds = 0
        self._active: list[StepRecord] = []
        self._lock = threading.Lock()

    def _record(self, r: ChatResult, role: str, step: str) -> CallRecord:
        return self._append(CallRecord(role, step, r.t_start, r.t_end, r.tokens_in, r.tokens_out, r.finish_reason,
                                       not r.text.strip(), r.cached), step)

    def _chat(self, chat: ChatModel, messages: list[dict], max_tokens: int, role: str, step: str) -> ChatResult:
        """chat() with accounting; a call that raises is recorded (own interval, zero tokens) and the error re-raised."""
        t0 = time.perf_counter()
        try:
            r = chat.chat(messages, max_tokens, role=role)
        except Exception as e:
            self._append(CallRecord(role, step, t0, time.perf_counter(), 0, 0, None, True, False, True, type(e).__name__), step)
            raise
        self._record(r, role, step)
        return r

    def _append(self, rec: CallRecord, step: str) -> CallRecord:
        with self._lock:
            self.calls.append(rec)
            for s in reversed(self._active):
                if s.name == step:
                    s.calls.append(rec)
                    break
        return rec

    def call(self, chat: ChatModel, messages: list[dict], max_tokens: int, role: str, step: str) -> ChatResult:
        """One sequential model call (one round; a call that raises still counts as a round and as a call)."""
        with self._lock:
            self.rounds += 1
        return self._chat(chat, messages, max_tokens, role, step)

    def parallel(self, chat: ChatModel, requests: list[tuple[list[dict], int, str]], step: str) -> list[ChatResult]:
        """Several calls at once, as one round. Each request is (messages, max_tokens, role); results keep order."""
        if not requests:
            return []
        with self._lock:
            self.rounds += 1

        def one(req: tuple[list[dict], int, str]) -> ChatResult:
            return self._chat(chat, req[0], req[1], req[2], step)

        with ThreadPoolExecutor(max_workers=len(requests)) as ex:
            return list(ex.map(one, requests))

    @contextmanager
    def step(self, name: str) -> Iterator[StepRecord]:
        """Record a step's start and end (relative to the question start); calls made with this step name inside the
        block are attached to it."""
        rec = StepRecord(name, time.perf_counter() - self.t0)
        with self._lock:
            self._active.append(rec)
        try:
            yield rec
        finally:
            rec.t_end = time.perf_counter() - self.t0
            with self._lock:
                self._active.remove(rec)
                self.steps.append(rec)

    @property
    def n_model_calls(self) -> int:
        return len(self.calls)

    @property
    def model_steps_in_a_row(self) -> int:
        """Sequential model rounds: each single call is one, a parallel batch is one."""
        return self.rounds

    @property
    def tokens_in(self) -> int:
        return sum(c.tokens_in for c in self.calls)

    @property
    def tokens_out(self) -> int:
        return sum(c.tokens_out for c in self.calls)

    @property
    def n_empty(self) -> int:
        return sum(c.empty for c in self.calls)

    @property
    def answer_gpu_s(self) -> float:
        return union_length([(c.t_start, c.t_end) for c in self.calls])

    def steps_summary(self) -> list[dict]:
        """Rows for answers.jsonl: {name, t_start, t_end, n_calls, tokens_in, tokens_out}, in time order."""
        return [{"name": s.name, "t_start": s.t_start, "t_end": s.t_end, "n_calls": len(s.calls),
                 "tokens_in": sum(c.tokens_in for c in s.calls), "tokens_out": sum(c.tokens_out for c in s.calls)}
                for s in sorted(self.steps, key=lambda s: s.t_start)]
