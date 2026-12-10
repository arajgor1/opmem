import os
import types

import pytest

from opmem.llm import CachedChat, ChatResult, FakeChat, OpenAIChat, parse_json


def test_parse_json():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('text ```json\n{"a": [1, 2]}\n``` tail') == {"a": [1, 2]}
    assert parse_json('pre {"q": "has } brace", "n": {"x": 1}} post') == {"q": "has } brace", "n": {"x": 1}}
    assert parse_json("no json here") is None
    assert parse_json("[1, 2]") is None
    assert parse_json('{"a": ') is None


def test_cached_chat(tmp_path):
    n = []
    inner = FakeChat(lambda m, mt, role: n.append(1) or "hello")
    inner.model, inner.temperature = "m1", 0.0
    c = CachedChat(inner, str(tmp_path / "c.sqlite"))
    m = [{"role": "user", "content": "q \u2028 x"}]
    a = c.chat(m, 50, role="r")
    b = c.chat(m, 50, role="r")
    assert not a.cached and b.cached and b.text == "hello" and b.t_start == b.t_end
    assert (b.tokens_in, b.tokens_out) == (a.tokens_in, a.tokens_out)
    c.chat(m, 51)                                  # max_tokens is part of the key
    assert len(n) == 2
    c2 = CachedChat(inner, str(tmp_path / "c.sqlite"))     # persistent
    assert c2.chat(m, 50).cached
    inner.model = "m2"                              # model is part of the key
    assert not c2.chat(m, 50).cached


def _fake_client(log):
    class Comp:
        def create(self, **kw):
            log.append(kw)
            msg = types.SimpleNamespace(content="out")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")],
                                         usage=types.SimpleNamespace(prompt_tokens=7, completion_tokens=3))

    class C:
        chat = types.SimpleNamespace(completions=Comp())

        def with_options(self, **kw):
            log.append(("opts", kw))
            return self

    return C()


def test_openai_chat_no_key_and_result():
    log = []
    ch = OpenAIChat("http://localhost:1/v1", "gemma", timeout=5)      # no network at construction
    ch._client = _fake_client(log)
    r = ch.chat([{"role": "user", "content": "hi"}], 12, role="answer")
    assert isinstance(r, ChatResult) and (r.text, r.tokens_in, r.tokens_out, r.finish_reason) == ("out", 7, 3, "stop")
    assert r.t_end >= r.t_start and not r.cached
    assert log == [{"model": "gemma", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 12,
                    "temperature": 0.0}]


def test_openai_chat_key_read_at_call_time_and_never_stored(monkeypatch):
    log = []
    monkeypatch.delenv("OPMEM_TEST_KEY", raising=False)
    ch = OpenAIChat("http://localhost:1/v1", "gemma", api_key_env="OPMEM_TEST_KEY")
    monkeypatch.setenv("OPMEM_TEST_KEY", "sk-secret-123")           # set after construction
    ch._client = _fake_client(log)
    ch.chat([{"role": "user", "content": "hi"}], 5)
    assert log[0]["extra_headers"] == {"Authorization": "Bearer sk-secret-123"}
    assert "sk-secret-123" not in repr(vars(ch)) and "sk-secret-123" not in repr(ch.__dict__.values())
    monkeypatch.delenv("OPMEM_TEST_KEY")
    with pytest.raises(KeyError):
        ch.chat([{"role": "user", "content": "hi"}], 5)


def test_fake_chat_records():
    f = FakeChat(lambda m, mt, role: role.upper())
    r = f.chat([{"role": "user", "content": "abcd"}], 9, role="read")
    assert r.text == "READ" and f.calls[0][1:] == (9, "read")


def _mock_endpoint():
    import httpx2
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                          "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    return seen, httpx2.Client(transport=httpx2.MockTransport(handler))


# ambient SDK settings that must never reach the configured endpoint
AMBIENT = {"OPENAI_ORG_ID": "org-LEAK", "OPENAI_PROJECT_ID": "proj-LEAK", "OPENAI_" + "API_KEY": "ambient-LEAK",
           "OPENAI_CUSTOM_HEADERS": "X-Evil: leak\nAuthorization: Bearer custom-LEAK",
           "OPENAI_" + "ADMIN_KEY": "admin-LEAK", "OPENAI_BASE_URL": "http://evil.example/v1"}


def _assert_clean(req, authorization):
    blob = " ".join(f"{k}:{v}" for k, v in req.headers.items()).lower() + str(req.url).lower()
    assert "leak" not in blob and "evil" not in blob
    assert req.headers["authorization"] == authorization
    assert "openai-organization" not in req.headers and "openai-project" not in req.headers
    assert req.url.host == "localhost"


def test_sdk_environment_never_reaches_the_endpoint(monkeypatch):
    for k, v in AMBIENT.items():
        monkeypatch.setenv(k, v)
    seen, http = _mock_endpoint()
    ch = OpenAIChat("http://localhost:1/v1", "gemma", http_client=http)
    assert ch.chat([{"role": "user", "content": "hi"}], 5).text == "ok"
    _assert_clean(seen[0], "Bearer EMPTY")
    import os
    assert all(os.environ[k] == v for k, v in AMBIENT.items())              # the environment is restored


def test_named_credential_is_the_only_one_sent(monkeypatch):
    for k, v in AMBIENT.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("OPMEM_TEST_CRED", "real-123")
    seen, http = _mock_endpoint()
    ch = OpenAIChat("http://localhost:1/v1", "gemma", api_key_env="OPMEM_TEST_CRED", http_client=http)
    ch.chat([{"role": "user", "content": "hi"}], 5)
    ch.chat([{"role": "user", "content": "hi"}], 5)
    assert len(seen) == 2
    for req in seen:
        _assert_clean(req, "Bearer real-123")
    assert "real-123" not in repr(vars(ch)) and "real-123" not in repr(vars(ch._client))


# ------------------------------------------------------------------ default-off hooks: extra_body and cost


def _body(req):
    import json as _json
    return _json.loads(req.content)


def test_extra_body_none_sends_exactly_the_request_of_before():
    seen, http = _mock_endpoint()
    OpenAIChat("http://localhost:1/v1", "gemma", http_client=http).chat([{"role": "user", "content": "hi"}], 5)
    assert _body(seen[0]) == {"model": "gemma", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5,
                              "temperature": 0.0}
    assert OpenAIChat("http://localhost:1/v1", "gemma").extra_body is None


def test_extra_body_is_merged_into_the_request_and_copied():
    seen, http = _mock_endpoint()
    extra = {"provider": {"order": ["x"]}, "reasoning": {"enabled": False}}
    ch = OpenAIChat("http://localhost:1/v1", "gemma", http_client=http, extra_body=extra)
    extra["provider"]["order"].append("mutated")                 # the caller's dict is not shared
    ch.chat([{"role": "user", "content": "hi"}], 5)
    body = _body(seen[0])
    assert body["provider"] == {"order": ["x"]} and body["reasoning"] == {"enabled": False}
    assert body["model"] == "gemma" and body["max_tokens"] == 5


@pytest.mark.parametrize("bad", [{"Authorization": "x"}, {"API_KEY": "x"}, {"a": {"Headers": {}}}, {"a": [{"api_key": 1}]},
                                 {"X-Api-Key": 1}, {"x_apikey": 1}, {"a": {"access-token": 1}}, {"client_secret": 1},
                                 {"Pass_Word": 1}, {"password": 1}, {"a": {"accessKey": 1}}, {"key": 1}, {"auth": 1},
                                 {"extra_headers": {}}, {"a": {"Bearer-Auth": 1}},
                                 {"model": "x"}, {"Messages": []}, {"max_tokens": 1}, {"max-tokens": 1},
                                 {"temperature": 1}, {"stream": True}, {"n": 2}])
def test_extra_body_refuses_credentials_and_headers(bad):
    with pytest.raises(ValueError):
        OpenAIChat("http://localhost:1/v1", "gemma", extra_body=bad)
    with pytest.raises(ValueError):
        OpenAIChat("http://localhost:1/v1", "gemma", extra_body=["not", "a", "dict"])


def _cost_endpoint(usage):
    import httpx2
    return httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(
        200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": usage})))


@pytest.mark.parametrize("usage,want", [({"prompt_tokens": 1, "completion_tokens": 1}, None),
                                        ({"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.00123}, 0.00123),
                                        ({"prompt_tokens": 1, "completion_tokens": 1, "cost": "0.5"}, 0.5),
                                        ({"prompt_tokens": 1, "completion_tokens": 1, "cost": None}, None),
                                        ({"prompt_tokens": 1, "completion_tokens": 1, "cost": "n/a"}, None)])
def test_reported_cost_is_read_from_usage(usage, want):
    r = OpenAIChat("http://localhost:1/v1", "gemma", http_client=_cost_endpoint(usage)).chat(
        [{"role": "user", "content": "hi"}], 5)
    assert r.cost == want and r.tokens_in == 1


def test_cost_default_and_cache(tmp_path):
    from opmem.llm import ChatResult
    assert ChatResult("a", 1, 1, 0.0, 0.0).cost is None
    inner = FakeChat(lambda m, mt, role: "x")
    c = CachedChat(inner, str(tmp_path / "c.db"))
    first = c.chat([{"role": "user", "content": "q"}], 5)
    hit = c.chat([{"role": "user", "content": "q"}], 5)
    assert first.cost is None and hit.cached and hit.cost == 0.0


def test_memory_request_extra_reaches_the_request_and_is_validated(tmp_path):
    from opmem import Memory
    from opmem.embed import HashEmbedder
    with pytest.raises(ValueError):
        Memory(str(tmp_path / "a.db"), model="m", base_url="http://localhost:1/v1", embedder=HashEmbedder(),
               request_extra={"headers": {}})
    m = Memory(str(tmp_path / "b.db"), model="m", base_url="http://localhost:1/v1", embedder=HashEmbedder(),
               request_extra={"reasoning": {"enabled": False}})
    assert m.chat._inner.extra_body == {"reasoning": {"enabled": False}}
    m.close()
    m = Memory(str(tmp_path / "c.db"), model="m", base_url="http://localhost:1/v1", embedder=HashEmbedder())
    assert m.chat._inner.extra_body is None
    m.close()


def test_extra_body_accepts_the_scorecard_settings_and_harmless_keys():
    ok = {"provider": {"order": ["a", "b"], "allow_fallbacks": False}, "reasoning": {"enabled": False},
          "usage": {"include": True}}
    assert OpenAIChat("http://localhost:1/v1", "m", extra_body=ok).extra_body == ok
    harmless = {"reasoning": {"max_tokens": 100, "effort": "low"}, "top_k": 5, "provider": {"sort": "price"},
                "chat_template_kwargs": {"enable_thinking": False}}
    OpenAIChat("http://localhost:1/v1", "m", extra_body=harmless)
    nested_own_names = {"options": {"model": "x", "n": 2, "stream": False}}        # only the top level is reserved
    OpenAIChat("http://localhost:1/v1", "m", extra_body=nested_own_names)


def test_extra_body_refuses_max_completion_tokens_at_the_top_level():
    import pytest
    from opmem.llm import OpenAIChat
    for k in ("max_completion_tokens", "max-completion-tokens"):
        with pytest.raises(ValueError):
            OpenAIChat(base_url="http://127.0.0.1:9/v1", model="m", extra_body={k: 10})
    OpenAIChat(base_url="http://127.0.0.1:9/v1", model="m", extra_body={"reasoning": {"max_completion_tokens": 10}})
