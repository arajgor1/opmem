from pathlib import Path

import pytest

from opmem.config import ConfigError, resolve_config

CWD, HOME = Path("/work/proj"), Path("/home/u")


def cfg(argv=(), env=None):
    return resolve_config(argv, env or {}, CWD, HOME)


def test_defaults_are_project_store_without_model():
    c = cfg()
    assert c.path == CWD / ".opmem" / "memory.db" and c.scope == "project"
    assert c.user_id == "default" and c.model is None and c.embedder == "default"


def test_global_scope_by_flag_and_env():
    assert cfg(["--global"]).path == HOME / ".opmem" / "global.db"
    assert cfg(env={"OPMEM_SCOPE": "global"}).path == HOME / ".opmem" / "global.db"
    assert cfg(env={"OPMEM_SCOPE": "Project"}).scope == "project"
    with pytest.raises(ConfigError):
        cfg(env={"OPMEM_SCOPE": "everywhere"})


def test_explicit_path_wins_and_flag_beats_env(tmp_path):
    abs_p = str(tmp_path / "a.db")
    assert cfg(env={"OPMEM_PATH": abs_p, "OPMEM_SCOPE": "global"}).path == Path(abs_p)
    assert cfg(["--path", "rel/x.db"]).path == CWD / "rel" / "x.db"
    assert cfg(["--path", abs_p], {"OPMEM_PATH": "/other.db"}).path == Path(abs_p)
    assert cfg(env={"OPMEM_PATH": "  "}).scope == "project"


def test_model_settings_from_env_and_flags():
    env = {"OPMEM_MODEL": "llama3", "OPMEM_BASE_URL": "http://localhost:11434/v1", "OPMEM_API_KEY_ENV": "MY_KEY"}
    c = cfg(env=env)
    assert (c.model, c.base_url, c.api_key_env) == ("llama3", "http://localhost:11434/v1", "MY_KEY")
    assert cfg(["--model", "qwen"], env).model == "qwen"


def test_model_needs_base_url_so_nothing_defaults_to_a_hosted_api():
    with pytest.raises(ConfigError, match="BASE_URL"):
        cfg(env={"OPMEM_MODEL": "m"})


def test_api_key_env_is_a_name_never_a_key():
    secret = "sk-abcdef1234567890SECRET"
    with pytest.raises(ConfigError) as e:
        cfg(env={"OPMEM_MODEL": "m", "OPMEM_BASE_URL": "http://x/v1", "OPMEM_API_KEY_ENV": secret})
    assert secret not in str(e.value)
    for bad in ["has space", "lower_case", "sk_live_ABC", "hf_ABCDEF", "gsk_X", "AIzaSyXYZ", "xai-abc", "ghp_abc",
                "github_pat_abc", "A" * 40 + "9", "A" * 65]:
        with pytest.raises(ConfigError, match="must name an environment variable") as e:
            cfg(["--api-key-env", bad])
        assert bad not in str(e.value)
    for good in ["MY_VAR", "SOME_NAME", "_X", "OLLAMA_TOKEN_2", "HF_TOKEN", "GSK_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY"]:
        assert cfg(["--model", "m", "--base-url", "http://x/v1", "--api-key-env", good]).api_key_env == good


def test_model_fields_ignored_without_model_and_embedder_choice():
    c = cfg(env={"OPMEM_BASE_URL": "http://x/v1", "OPMEM_API_KEY_ENV": "K"})
    assert c.model is None and c.base_url is None and c.api_key_env is None
    assert cfg(["--embedder", "hash"]).embedder == "hash"
    with pytest.raises(ConfigError):
        cfg(env={"OPMEM_EMBEDDER": "bogus"})
    assert cfg(["--user", "bob"]).user_id == "bob"
    # precedence: explicit path > global scope > project
    assert cfg(["--global", "--path", "/p.db"]).path == Path("/p.db")


def test_base_url_is_validated_without_echoing_it():
    for bad in ["localhost:11434/v1", "ftp://host/v1", "http://", "http://host:99999/v1", "http://host:abc/v1", "not a url",
                "http://[::1/v1", "http://user:pw@/v1?k=SECRETQ"]:
        with pytest.raises(ConfigError, match=r"not a valid http\(s\) URL") as e:
            cfg(["--model", "m", "--base-url", bad])
        assert bad not in str(e.value) and "SECRETQ" not in str(e.value)
    with pytest.raises(ConfigError, match="not a valid"):
        cfg(env={"OPMEM_BASE_URL": "ftp://x"})
    for good in ["http://localhost:11434/v1", "https://api.example.com/v1", "http://[::1]:8080/v1"]:
        assert cfg(["--model", "m", "--base-url", good]).base_url == good
