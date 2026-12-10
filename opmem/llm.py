"""Chat-model interface for the product code path.

`ChatModel` is anything with `chat(messages, max_tokens, *, role="") -> ChatResult`. `OpenAIChat` talks to any
OpenAI-compatible endpoint (a vLLM server, in the speed test). Caching is off unless a chat
model is wrapped in `CachedChat`. `FakeChat` scripts replies for tests. Nothing here touches the network at import.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable


@dataclass
class ChatResult:
    """One model reply with its accounting. t_start and t_end are time.perf_counter() values around the call."""
    text: str
    tokens_in: int
    tokens_out: int
    t_start: float
    t_end: float
    finish_reason: str | None = None
    cached: bool = False
    cost: float | None = None        # the endpoint's reported cost of this call (usage.cost), None when it reports none


@runtime_checkable
class ChatModel(Protocol):
    def chat(self, messages: list[dict], max_tokens: int, *, role: str = "") -> ChatResult: ...


# Variables the openai SDK reads on its own and would send to (or use for) the configured endpoint.
_SDK_ENV = ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS", "OPENAI_ADMIN_KEY", "OPENAI_WEBHOOK_SECRET",
            "OPENAI_BASE_URL")
_ENV_LOCK = threading.Lock()


@contextmanager
def _without_sdk_env():
    """Hide the SDK's ambient OPENAI_* settings while a client is constructed (the SDK has no switch to ignore them), so
    nothing but what opmem passes explicitly reaches the endpoint. The variables are restored at once."""
    with _ENV_LOCK:
        saved = {k: os.environ.pop(k) for k in _SDK_ENV if k in os.environ}
        try:
            yield
        finally:
            os.environ.update(saved)


_SECRET_PARTS = ("auth", "apikey", "secret", "password", "header")      # a normalised key containing one is refused
_OWN_FIELDS = ("model", "messages", "maxtokens", "maxcompletiontokens", "temperature", "stream", "n")    # top level: opmem sets these itself


def _normal_key(k) -> str:
    return str(k).lower().replace("-", "").replace("_", "")


def _credential_like(n: str) -> bool:
    """A normalised key (lower case, no '-' or '_') that names a credential or header: it contains auth, apikey, secret,
    password or header, or is/ends with 'key' (apikey, xapikey, accesskey), or contains 'token' without ending in
    'tokens' (a count such as max_tokens is a setting; 'access_token' is a credential). 'provider', 'order',
    'allow_fallbacks', 'reasoning', 'enabled', 'usage', 'include' are not."""
    return (any(p in n for p in _SECRET_PARTS) or n.endswith("key") or ("token" in n and not n.endswith("tokens")))


def _check_extra_body(value, path: str = "extra_body", top: bool = True) -> None:
    """Refuse credential-like or header-like keys at any depth (see `_credential_like`) and, at the top level, the
    request fields opmem sets itself. The key goes out only as the Authorization header built from `api_key_env`."""
    if isinstance(value, dict):
        for k, v in value.items():
            n = _normal_key(k)
            if _credential_like(n):
                raise ValueError(f"{path} must not contain a {k!r} entry (credentials and headers are not request settings)")
            if top and n in _OWN_FIELDS:
                raise ValueError(f"{path} must not set {k!r}: opmem sets the model, messages, max_tokens, temperature, "
                                 "stream and n of a request itself")
            _check_extra_body(v, f"{path}.{k}", False)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _check_extra_body(v, path, False)


def _reported_cost(usage) -> float | None:
    """`usage.cost` (an attribute, or an extra field the SDK kept) as a float, or None when absent or not a number."""
    if usage is None:
        return None
    raw = getattr(usage, "cost", None)
    if raw is None:
        raw = (getattr(usage, "model_extra", None) or {}).get("cost")
    try:
        return None if raw is None or isinstance(raw, bool) else float(raw)
    except (TypeError, ValueError):
        return None


class OpenAIChat:
    """Chat completions over the `openai` SDK against an OpenAI-compatible base_url.

    If `api_key_env` is given, the key is read from that environment variable at call time and is neither stored on
    the object nor logged; otherwise the placeholder key "EMPTY" is used (a local vLLM server needs none). The key goes
    out as a per-request Authorization header, so the client never holds it. The SDK's own environment settings
    (OPENAI_ORG_ID, OPENAI_PROJECT_ID, OPENAI_CUSTOM_HEADERS, OPENAI_BASE_URL, ...) are ignored: the only headers sent
    are the SDK's standard ones and that Authorization.

    `extra_body` (advanced, default None) is a dict merged into every request body as the SDK's `extra_body`, e.g. a
    provider routing or reasoning setting; it is copied at construction and may not contain credentials or headers
    (ValueError). With None the request is exactly what it was before this option existed.
    """

    def __init__(self, base_url: str, model: str, api_key_env: str | None = None, temperature: float = 0.0,
                 timeout: float = 300, max_retries: int = 2, http_client=None, extra_body: dict | None = None) -> None:
        from openai import OpenAI
        if extra_body is not None:
            if not isinstance(extra_body, dict):
                raise ValueError("extra_body must be a dict or None")
            _check_extra_body(extra_body)
        self.extra_body = copy.deepcopy(extra_body)
        self.model, self.temperature, self.base_url = model, temperature, base_url
        self.api_key_env = api_key_env
        with _without_sdk_env():
            self._client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout, max_retries=max_retries,
                                  http_client=http_client)

    def chat(self, messages: list[dict], max_tokens: int, *, role: str = "") -> ChatResult:
        extra = {"extra_headers": {"Authorization": "Bearer " + os.environ[self.api_key_env]}} if self.api_key_env else {}
        if self.extra_body is not None:
            extra["extra_body"] = copy.deepcopy(self.extra_body)
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(model=self.model, messages=messages, max_tokens=max_tokens,
                                                    temperature=self.temperature, **extra)
        t1 = time.perf_counter()
        if not resp.choices:
            raise RuntimeError("model returned no choices")
        u = resp.usage
        return ChatResult(text=resp.choices[0].message.content or "",
                          tokens_in=int(getattr(u, "prompt_tokens", 0) or 0) if u else 0,
                          tokens_out=int(getattr(u, "completion_tokens", 0) or 0) if u else 0,
                          t_start=t0, t_end=t1, finish_reason=resp.choices[0].finish_reason, cost=_reported_cost(u))


class CachedChat:
    """Persistent response cache around another chat model (sqlite). Key: model, messages, max_tokens, temperature.

    A hit returns cached=True with t_start == t_end, so it adds nothing to a trace's GPU time, and cost=0.0 (a hit
    costs nothing; the cost of the original call is not stored). A miss returns the inner result, cost included. The key
    also covers the inner model's `extra_body`, when it has one. Never wrap a model in this for a timed run.
    """

    def __init__(self, inner: ChatModel, sqlite_path: str) -> None:
        self.inner = inner
        self._lock = threading.Lock()
        self._db = sqlite3.connect(sqlite_path, check_same_thread=False, timeout=60)
        self._db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self._db.commit()

    def _key(self, messages: list[dict], max_tokens: int) -> str:
        blob = [getattr(self.inner, "model", ""), messages, max_tokens, getattr(self.inner, "temperature", None)]
        if getattr(self.inner, "extra_body", None) is not None:
            blob.append(self.inner.extra_body)
        return hashlib.sha256(json.dumps(blob, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def chat(self, messages: list[dict], max_tokens: int, *, role: str = "") -> ChatResult:
        k = self._key(messages, max_tokens)
        with self._lock:
            row = self._db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        if row:
            d = json.loads(row[0])
            now = time.perf_counter()
            return ChatResult(d["text"], d["tokens_in"], d["tokens_out"], now, now, d.get("finish_reason"), True, 0.0)
        r = self.inner.chat(messages, max_tokens, role=role)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, json.dumps(
                {"text": r.text, "tokens_in": r.tokens_in, "tokens_out": r.tokens_out,
                 "finish_reason": r.finish_reason})))
            self._db.commit()
        return r


class FakeChat:
    """Scripted chat model for tests. `fn(messages, max_tokens, role)` returns the reply text. Calls are recorded in
    `calls` as (messages, max_tokens, role). `delay` seconds are slept per call so intervals have a length."""

    def __init__(self, fn: Callable[[list[dict], int, str], str], delay: float = 0.0) -> None:
        self.fn, self.delay = fn, delay
        self.calls: list[tuple[list[dict], int, str]] = []
        self._lock = threading.Lock()

    def chat(self, messages: list[dict], max_tokens: int, *, role: str = "") -> ChatResult:
        t0 = time.perf_counter()
        with self._lock:
            self.calls.append((messages, max_tokens, role))
        text = self.fn(messages, max_tokens, role)
        if self.delay:
            time.sleep(self.delay)
        return ChatResult(text, sum(len(m["content"]) for m in messages) // 4, len(text) // 4, t0,
                          time.perf_counter(), "stop")


_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def parse_json(text: str) -> dict | None:
    """First JSON object in a reply (fenced or bare). None if there is none. (From the research code.)"""
    m = _FENCE.search(text)
    cands = [m.group(1)] if m else []
    depth, start, in_str, esc = 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                cands.append(text[start:i + 1])
                break
    for c in cands:
        try:
            v = json.loads(c)
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            continue
    return None
