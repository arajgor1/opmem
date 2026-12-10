"""Every tool through the SDK's in-process client; `ask` with a fake model injected into the Memory."""
import anyio
import httpx
import openai
import pytest
from mcp.client import Client

from opmem import Memory
from opmem.embed import HashEmbedder
from opmem.llm import FakeChat
from opmem.mcp_server import build_server
from tests.opmem.lib_helpers import SECRET_A, fake_chat


def run(coro_fn):
    return anyio.run(coro_fn)


def call_all(mem, steps, endpoint=None):
    async def main():
        async with Client(build_server(mem, endpoint=endpoint)) as c:
            return await steps(c)
    return run(main)


def text(r):
    return "\n".join(b.text for b in r.content)


def test_tools_without_model_and_ask_absent(tmp_path):
    mem = Memory(str(tmp_path / "m.db"), embedder=HashEmbedder())

    async def steps(c):
        names = {t.name for t in (await c.list_tools()).tools}
        assert names == {"remember", "recall", "forget", "stats"}
        r = await c.call_tool("remember", {"text": f"My Zorblax code is {SECRET_A}.", "session": "s1", "tags": ["code"]})
        assert not r.is_error and r.structured_content["session"] == "s1"
        ids = r.structured_content["ids"]
        r2 = await c.call_tool("remember", {"text": "I prefer tea over coffee."})
        assert len(r2.structured_content["session"]) == 32
        r = await c.call_tool("recall", {"query": "Zorblax code"})
        hit = r.structured_content["results"][0]
        assert SECRET_A in hit["quote"] and hit["source_id"] == ids[0] and hit["session"] == "s1" and hit["timestamp"]
        assert SECRET_A in text(r) and f"memory_id={ids[0]}" in text(r) and "session=s1" in text(r)
        r = await c.call_tool("recall", {"query": "Zorblax", "mode": "keyword", "limit": 1})
        assert len(r.structured_content["results"]) == 1
        assert (await c.call_tool("recall", {"query": "x", "limit": 0})).is_error
        assert (await c.call_tool("recall", {"query": "x", "mode": "bogus"})).is_error
        r = await c.call_tool("recall", {"query": "   "})
        assert r.is_error and "must not be empty" in text(r)
        s = await c.call_tool("stats", {})
        assert s.structured_content["rounds"] == 2 and "rounds=2" in text(s)
        # forget: confirmation semantics
        r = await c.call_tool("forget", {})
        assert r.is_error and "exactly one" in text(r)
        assert (await c.call_tool("forget", {"all": True, "session": "s1"})).is_error
        assert (await c.call_tool("forget", {"all": False})).is_error
        assert (await c.call_tool("stats", {})).structured_content["rounds"] == 2
        r = await c.call_tool("forget", {"memory_id": ids[0]})
        assert r.structured_content["deleted"] == 1
        r = await c.call_tool("recall", {"query": "Zorblax code"})
        assert SECRET_A not in text(r)
        assert (await c.call_tool("forget", {"all": True})).structured_content["deleted"] == 1
        assert (await c.call_tool("stats", {})).structured_content["rounds"] == 0
        assert "No stored memories" in text(await c.call_tool("recall", {"query": "tea"}))
        assert (await c.call_tool("remember", {"text": "  "})).is_error
        assert (await c.call_tool("forget", {"session": "nope"})).structured_content["deleted"] == 0
    try:
        call_all(mem, steps)
    finally:
        mem.close()


def test_ask_registered_with_model_and_answers_with_quotes(tmp_path):
    mem = Memory(str(tmp_path / "m.db"), model=fake_chat(), embedder=HashEmbedder())

    async def steps(c):
        assert "ask" in {t.name for t in (await c.list_tools()).tools}
        await c.call_tool("remember", {"text": f"My Zorblax code is {SECRET_A}.", "session": "s1"})
        mem.flush(30)
        r = await c.call_tool("ask", {"question": "What is my Zorblax code?"})
        assert not r.is_error and r.structured_content["answer"].startswith("A-")
        assert any(SECRET_A in q["quote"] for q in r.structured_content["citations"])
        assert text(r).startswith("A-") and SECRET_A in text(r)
        assert (await c.call_tool("ask", {"question": "q", "mode": "slow"})).is_error
    try:
        call_all(mem, steps)
    finally:
        mem.close()


def test_ask_missing_key_is_a_tool_error_without_the_variable_name(tmp_path, monkeypatch):
    monkeypatch.delenv("OPMEM_TEST_KEY", raising=False)
    with pytest.warns(UserWarning, match="api_key_env is not set"):
        mem = Memory(str(tmp_path / "m.db"), model="some-model", base_url="http://127.0.0.1:9/v1",
                     api_key_env="OPMEM_TEST_KEY", embedder=HashEmbedder())

    async def steps(c):
        await c.call_tool("remember", {"text": "hello world"})
        r = await c.call_tool("ask", {"question": "hello?"})
        assert r.is_error and "api_key_env" in text(r) and "OPMEM_TEST_KEY" not in text(r)
    try:
        call_all(mem, steps)
    finally:
        mem.close()


def _raising(exc):
    def fn(messages, max_tokens, role):
        if role == "write":
            return '{"skeleton": [], "notes": []}'
        raise exc
    return FakeChat(fn)


_REQ = httpx.Request("POST", "http://localhost:11434/v1/chat/completions", headers={"Authorization": "Bearer HDRVALUE"})
_URL = "http://localhost:11434/v1"


@pytest.mark.parametrize("exc, expect", [
    (openai.APIConnectionError(request=_REQ), "unreachable"),
    (openai.APITimeoutError(request=_REQ), "timed out"),
    (openai.APIStatusError("boom HDRVALUE", response=httpx.Response(404, request=_REQ), body=None), "HTTP status 404"),
])
def test_ask_endpoint_errors_name_the_url_and_status_only(tmp_path, exc, expect):
    mem = Memory(str(tmp_path / "m.db"), model=_raising(exc), embedder=HashEmbedder())

    async def steps(c):
        await c.call_tool("remember", {"text": "hello world", "session": "s"})
        mem.flush(30)
        r = await c.call_tool("ask", {"question": "hello?"})
        assert r.is_error and _URL in text(r) and expect in text(r)
        assert "HDRVALUE" not in text(r) and "Authorization" not in text(r)
    try:
        call_all(mem, steps, endpoint=_URL)
    finally:
        mem.close()


def test_secret_value_never_reaches_tool_results(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_PROVIDER_VAR", "sk-THE-REAL-VALUE-123")
    mem = Memory(str(tmp_path / "m.db"), model="m", base_url="http://127.0.0.1:9/v1", api_key_env="MY_PROVIDER_VAR",
                 embedder=HashEmbedder())

    async def steps(c):
        await c.call_tool("remember", {"text": "hello world"})
        r = await c.call_tool("ask", {"question": "hello?"})
        assert r.is_error and "THE-REAL-VALUE" not in text(r) and "http://127.0.0.1:9/v1" in text(r)
    try:
        call_all(mem, steps, endpoint="http://127.0.0.1:9/v1")
    finally:
        mem.close()


def test_schemas_annotations_and_descriptions(tmp_path):
    mem = Memory(str(tmp_path / "m.db"), model=fake_chat(), embedder=HashEmbedder())

    async def steps(c):
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert tools["recall"].input_schema["properties"]["mode"]["enum"] == ["fast", "keyword"]
        assert tools["ask"].input_schema["properties"]["mode"]["enum"] == ["fast", "fast-max", "deep"]
        assert tools["forget"].annotations.destructive_hint is True
        assert tools["recall"].annotations.read_only_hint is True and tools["stats"].annotations.read_only_hint is True
        for t in tools.values():
            assert t.description and "\n " not in t.description
            for prop in t.input_schema.get("properties", {}).values():
                assert prop.get("description")
    try:
        call_all(mem, steps)
    finally:
        mem.close()


def test_safe_endpoint_strips_userinfo_query_and_fragment():
    from opmem.mcp_server import safe_endpoint
    assert safe_endpoint("http://user:pass@host/v1?key=x#frag") == "http://host/v1"
    assert safe_endpoint("https://u@[::1]:8080/v1/") == "https://[::1]:8080/v1/"
    assert safe_endpoint("http://localhost:11434/v1") == "http://localhost:11434/v1"
    assert safe_endpoint(None) is None


def test_endpoint_error_never_shows_userinfo_or_query(tmp_path):
    mem = Memory(str(tmp_path / "m.db"), model=_raising(openai.APIConnectionError(request=_REQ)), embedder=HashEmbedder())

    async def steps(c):
        await c.call_tool("remember", {"text": "hello world", "session": "s"})
        mem.flush(30)
        r = await c.call_tool("ask", {"question": "hello?"})
        assert r.is_error and "http://localhost:11434/v1 unreachable" in text(r)
        for leak in ("user", "pass", "key=x", "@"):
            assert leak not in text(r)
    try:
        call_all(mem, steps, endpoint="http://user:pass@localhost:11434/v1?key=x")
    finally:
        mem.close()
