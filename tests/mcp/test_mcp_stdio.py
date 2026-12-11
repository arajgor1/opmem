"""Start the server as a subprocess over stdio and use it through the SDK's stdio client."""
import os
import shutil
import sys
import sysconfig
from pathlib import Path

import anyio
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

SECRET = "Quillfeather-Zeppelin-4417"


def params(args, cwd, env=None):
    return StdioServerParameters(command=sys.executable, args=["-m", "opmem.mcp_server", *args], cwd=str(cwd),
                                 env=env or {})


def roundtrip(p):
    async def main():
        async with Client(p) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            r = await c.call_tool("remember", {"text": f"My Zorblax code is {SECRET}."})
            assert not r.is_error
            q = await c.call_tool("recall", {"query": "Zorblax code"})
            return names, q
    return anyio.run(main)


def test_remember_then_recall_with_explicit_path(tmp_path):
    db = tmp_path / "sub" / "m.db"
    names, q = roundtrip(params(["--embedder", "hash"], tmp_path, {"OPMEM_PATH": str(db)}))
    assert names == {"remember", "recall", "forget", "stats"}
    assert SECRET in q.structured_content["results"][0]["quote"]
    assert db.exists()


def test_default_store_is_under_the_start_folder_and_nowhere_else(tmp_path):
    work = tmp_path / "proj"
    work.mkdir()
    _, q = roundtrip(params(["--embedder", "hash"], work))
    assert SECRET in q.structured_content["results"][0]["quote"]
    assert (work / ".opmem" / "memory.db").exists()
    assert {p.name for p in work.iterdir()} == {".opmem"}


def test_bad_config_exits_with_message_on_stderr(tmp_path, capfd):
    import subprocess
    r = subprocess.run([sys.executable, "-m", "opmem.mcp_server", "--model", "m"], cwd=tmp_path, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 2 and r.stdout == "" and "BASE_URL" in r.stderr


def test_console_script_if_installed(tmp_path):
    # Console scripts go to the interpreter's scripts directory. In a venv that is next to python(.exe); with a
    # system Python on Windows (e.g. GitHub's hosted toolcache) it is the separate Scripts\ folder.
    dirs = [sysconfig.get_path("scripts"), str(Path(sys.executable).parent)]
    exe = shutil.which("opmem-mcp", path=os.pathsep.join(dirs))
    assert exe is not None, "opmem-mcp must be installed (editable) here"

    async def main():
        p = StdioServerParameters(command=exe, args=["--embedder", "hash"], cwd=str(tmp_path), env={})
        async with Client(p) as c:
            await c.call_tool("remember", {"text": f"code {SECRET}"})
            return await c.call_tool("recall", {"query": "code"})
    assert SECRET in anyio.run(main).structured_content["results"][0]["quote"]


def _run_main(script, tmp_path, env_extra=None):
    import os
    import subprocess
    env = {**os.environ, **(env_extra or {})}
    return subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                          stdin=subprocess.DEVNULL, env=env)


def test_prints_during_memory_construction_do_not_reach_stdout(tmp_path):
    script = (
        "import os, opmem.mcp_server as s\n"
        "orig = s.Memory\n"
        "class Noisy(orig):\n"
        "    def __init__(self, *a, **k):\n"
        "        print('NOISE-PRINT'); os.write(1, b'NOISE-FD\n'); super().__init__(*a, **k)\n"
        "s.Memory = Noisy\n"
        "s.main(['--embedder', 'hash'])\n")
    r = _run_main(script, tmp_path)
    assert r.stdout == ""
    assert "NOISE-PRINT" in r.stderr and "NOISE-FD" in r.stderr


def test_value_in_the_name_setting_is_never_echoed(tmp_path):
    secret = "sk-LIVE-abc123VALUE"
    r = _run_main("import opmem.mcp_server as s; s.main()", tmp_path,
                  {"OPMEM_MODEL": "m", "OPMEM_BASE_URL": "http://localhost:11434/v1", "OPMEM_API_KEY_ENV": secret})
    assert r.returncode == 2 and "must name an environment variable" in r.stderr
    assert secret not in r.stdout + r.stderr and r.stdout == ""


def test_unusable_store_folder_exits_cleanly(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    r = _run_main("import opmem.mcp_server as s; s.main(['--embedder','hash'])", tmp_path,
                  {"OPMEM_PATH": str(blocker / "sub" / "m.db")})
    assert r.returncode == 2 and "cannot open the store" in r.stderr and "Traceback" not in r.stderr
    assert r.stdout == ""


def test_bad_base_url_exits_2_without_echo(tmp_path):
    bad = "ftp://user:pw@host/v1?k=SECRETQ"
    r = _run_main("import opmem.mcp_server as s; s.main()", tmp_path, {"OPMEM_MODEL": "m", "OPMEM_BASE_URL": bad})
    assert r.returncode == 2 and "OPMEM_BASE_URL is not a valid http(s) URL" in r.stderr
    assert "SECRETQ" not in r.stdout + r.stderr and "user:pw" not in r.stderr
    assert r.stdout == ""
