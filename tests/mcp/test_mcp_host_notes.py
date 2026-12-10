"""Host-written notes through the MCP tools: remember(notes, names), recall's notes block, ask modes."""
from opmem import Memory
from opmem.embed import HashEmbedder
from opmem.llm import FakeChat
from opmem.mcp_server import DESC_REMEMBER, INSTRUCTIONS, NOTES_HEADER
from tests.opmem.lib_helpers import fake_fn

from .test_mcp_tools import call_all, text

DOG = "I adopted a beagle named Biscuit from the Maple Shelter."


def test_tool_text_gives_the_note_writing_instruction():
    assert "3 to 5 one-line notes about the user" in DESC_REMEMBER and "`names`" in DESC_REMEMBER
    assert "resolve \"yesterday\" or \"last week\" against today's date" in DESC_REMEMBER
    assert INSTRUCTIONS.endswith("When you call `remember`, also write `notes` and `names` as the tool describes; "
                                 "they make later recall much better.")


def test_remember_with_notes_then_recall_lists_notes_after_the_quotes(tmp_path):
    chat = FakeChat(fake_fn)
    mem = Memory(str(tmp_path / "m.db"), model=chat, embedder=HashEmbedder())

    async def steps(c):
        tools = {t.name: t for t in (await c.list_tools()).tools}
        props = tools["remember"].input_schema["properties"]
        assert {"text", "session", "tags", "notes", "names"} <= set(props) and tools["remember"].input_schema["required"] == ["text"]
        assert props["notes"]["description"] and props["names"]["description"]
        assert tools["recall"].input_schema["properties"]["notes_limit"]["default"] == 30
        r = await c.call_tool("remember", {"text": DOG, "session": "dogs",
                                           "notes": ["The user adopted a beagle named Biscuit.", "  "],
                                           "names": ["Biscuit", "Maple Shelter"]})
        assert not r.is_error and r.structured_content["session"] == "dogs"
        s = await c.call_tool("stats", {})
        assert s.structured_content["notes_by_source"] == {"model": 0, "host": 1} and s.structured_content["pending"] == 0
        rec = await c.call_tool("recall", {"query": "beagle named Biscuit"})
        body = text(rec)
        assert not rec.is_error and DOG in body
        assert body.index(DOG) < body.index(NOTES_HEADER)
        tail = body.split(NOTES_HEADER + "\n")[1]
        assert tail.startswith("- (dogs, 20") and tail.rstrip().endswith("The user adopted a beagle named Biscuit.")
        sc = rec.structured_content
        assert sc["notes"][0]["text"] == "The user adopted a beagle named Biscuit." and sc["notes"][0]["source"] == "host"
        assert sc["notes"][0]["session"] == "dogs" and len(sc["results"]) == 1
        none = await c.call_tool("recall", {"query": "beagle", "notes_limit": 0})
        assert NOTES_HEADER not in text(none) and none.structured_content["notes"] == []
        for bad in (-1, 31):
            err = await c.call_tool("recall", {"query": "beagle", "notes_limit": bad})
            assert err.is_error and "notes_limit" in text(err)
        a = await c.call_tool("ask", {"question": "What is my dog called?", "mode": "fast-max"})
        assert not a.is_error and a.structured_content["config"] == "fast-max" and a.structured_content["design"] == "FAST-B"
        b = await c.call_tool("ask", {"question": "What is my dog called?"})
        assert b.structured_content["config"] == "fast"
        assert "write" not in [x[2] for x in chat.calls]
    try:
        call_all(mem, steps)
    finally:
        mem.close()


def test_remember_without_notes_behaves_as_before_and_has_no_notes_block(tmp_path):
    mem = Memory(str(tmp_path / "m.db"), embedder=HashEmbedder())

    async def steps(c):
        r = await c.call_tool("remember", {"text": DOG, "session": "s"})
        assert not r.is_error and r.structured_content["ids"]
        mem.flush(30)
        s = await c.call_tool("stats", {})
        assert s.structured_content["notes"] == 0 and s.structured_content["processed"] == 1
        rec = await c.call_tool("recall", {"query": "beagle"})
        assert DOG in text(rec) and NOTES_HEADER not in text(rec) and rec.structured_content["notes"] == []
    try:
        call_all(mem, steps)
    finally:
        mem.close()


def test_remember_refuses_too_many_notes_or_names_and_stores_nothing(tmp_path):
    mem = Memory(str(tmp_path / "m.db"), embedder=HashEmbedder())

    async def steps(c):
        r = await c.call_tool("remember", {"text": DOG, "notes": [f"n{i}" for i in range(9)]})
        assert r.is_error and "at most 8" in text(r)
        r = await c.call_tool("remember", {"text": DOG, "names": [f"n{i}" for i in range(26)]})
        assert r.is_error and "at most 25" in text(r)
        s = await c.call_tool("stats", {})
        assert s.structured_content["sessions"] == 0
    try:
        call_all(mem, steps)
    finally:
        mem.close()


def test_forget_session_through_the_tool_removes_host_notes(tmp_path):
    mem = Memory(str(tmp_path / "m.db"), embedder=HashEmbedder())

    async def steps(c):
        await c.call_tool("remember", {"text": DOG, "session": "d", "notes": ["Biscuit is a beagle."]})
        f = await c.call_tool("forget", {"session": "d"})
        assert not f.is_error
        s = await c.call_tool("stats", {})
        assert s.structured_content["notes"] == 0 and s.structured_content["notes_by_source"]["host"] == 0
    try:
        call_all(mem, steps)
    finally:
        mem.close()


def test_recall_shows_up_to_30_notes_by_default(tmp_path):
    """The default matches the frozen `fast` design's 30 ranked notes (owner decision 2026-12-10)."""
    mem = Memory(str(tmp_path / "m.db"), embedder=HashEmbedder())

    async def steps(c):
        for s in range(5):
            notes = [f"The user's beagle Biscuit learned trick {s * 8 + k}." for k in range(8)]
            r = await c.call_tool("remember", {"text": f"{DOG} Session {s}.", "session": f"s{s}", "notes": notes})
            assert not r.is_error
        default = await c.call_tool("recall", {"query": "beagle Biscuit trick"})
        assert len(default.structured_content["notes"]) == 30
        ten = await c.call_tool("recall", {"query": "beagle Biscuit trick", "notes_limit": 10})
        assert len(ten.structured_content["notes"]) == 10
    try:
        call_all(mem, steps)
    finally:
        mem.close()
