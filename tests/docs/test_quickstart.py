"""The Python examples in docs/QUICKSTART.md that need no model run as written (HashEmbedder instead of the download)."""
import re
from pathlib import Path

import pytest

import opmem
import opmem.memory
from opmem.embed import HashEmbedder

QUICKSTART = Path(__file__).resolve().parents[2] / "docs" / "QUICKSTART.md"


def python_blocks() -> list[str]:
    return re.findall(r"```python\n(.*?)```", QUICKSTART.read_text(encoding="utf-8"), re.S)


def test_quickstart_has_blocks():
    blocks = python_blocks()
    assert any("needs a model" in b for b in blocks)
    assert any("needs a model" not in b for b in blocks)


def test_no_model_examples_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(opmem.memory, "FastEmbedder", lambda **kw: HashEmbedder())
    ran = 0
    for block in python_blocks():
        if "needs a model" in block:
            continue
        exec(compile(block, "QUICKSTART.md", "exec"), {"__name__": "__quickstart__"})
        ran += 1
    assert ran >= 1
    out = capsys.readouterr().out
    assert "Biscuit" in out                    # the search found the dog sentence
    assert "rounds deleted" in out
    assert "['chat-2']" in out                 # chat-1 was forgotten, chat-2 remains
    assert (tmp_path / "demo.db").exists()
    assert "Osaka" in out                      # the notes= example: the quote and the host-written note
    assert "Booked a flight to Osaka for 3 May" in out
    assert (tmp_path / "demo-notes.db").exists()


def test_wheel_names_match_version():
    wheel = f"opmem-{opmem.__version__}-py3-none-any.whl"
    for doc in (QUICKSTART, QUICKSTART.with_name("INSTALL.md")):
        text = doc.read_text(encoding="utf-8")
        assert wheel in text
        assert not re.search(r"opmem-0\.1\.0(?!a2)\S*\.whl", text)


def test_model_example_uses_real_signatures():
    """The model example is not run, but its calls must match the public API."""
    import inspect
    sig = inspect.signature(opmem.Memory.__init__).parameters
    block = next(b for b in python_blocks() if "needs a model" in b)
    for kw in re.findall(r"\b(model|base_url|api_key_env)=", block):
        assert kw in sig
    assert "user_id" in inspect.signature(opmem.Memory.ask).parameters
    assert "mem.ask(" in block
