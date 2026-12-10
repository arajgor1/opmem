import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_core_is_text_only_and_pulls_in_no_client():
    assert sorted(p.name for p in (ROOT / "opmem" / "core").glob("*.py")) == ["__init__.py", "text.py"]
    code = ("import sys\nsys.path.insert(0, %r)\nimport opmem.core.text\n"
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in {'modal','anthropic','openai','httpx'})\n"
            "print(bad)\n") % str(ROOT)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "[]", r.stdout


def test_text_header_and_verbatim_bm25():
    head = (ROOT / "opmem" / "core" / "text.py").read_text(encoding="utf-8")[:400]
    assert "e52f0757959a783154c6afa3b8714c59338f5648" in head
    from opmem.core.text import BM25
    b = BM25(["a b c", "a a d", "e f"])
    assert b.scores("a")[1] > b.scores("a")[0] > b.scores("a")[2] == 0
