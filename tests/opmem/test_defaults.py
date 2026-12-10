"""The library defaults are the frozen speed-test selection (B5 knobs, read only) plus alpha 2's additions."""
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from opmem import defaults
from opmem.embed import HashEmbedder
from opmem.fast import FastConfig
from opmem.memory import Memory

FROZEN = yaml.safe_load((Path(__file__).resolve().parent / "fixtures" / "frozen_speed_configs.yaml").read_text(encoding="utf-8"))
B5 = FROZEN["FAST-B"]["config"]
ALPHA2_KEYS = ("answer_prompt", "empty_fix", "notes_mode", "notes_k")


def knobs(cfg: FastConfig) -> dict:
    """The speed test's seven knobs of a config."""
    return {k: v for k, v in asdict(cfg).items() if k not in ALPHA2_KEYS}


def test_frozen_b5_still_parses_and_means_alpha_1():
    cfg = FastConfig(**B5)
    assert (cfg.answer_prompt, cfg.empty_fix, cfg.notes_mode, cfg.notes_k) == ("v1", False, "sessions", 0)
    assert FastConfig(**FROZEN["FAST-B-lex"]["config"]).notes is False
    assert set(B5) == set(knobs(cfg))


def test_defaults_are_frozen_b5_knobs_plus_alpha_2():
    assert defaults.FAST_DESIGN == "FAST-B"
    assert knobs(defaults.FAST_CONFIG) == B5 == knobs(defaults.FAST_MAX_CONFIG) == knobs(defaults.FAST_B_CONFIG)
    assert asdict(defaults.FAST_CONFIG) == {**B5, "answer_prompt": "v2", "empty_fix": True, "notes_mode": "ranked",
                                            "notes_k": 30}
    assert asdict(defaults.FAST_MAX_CONFIG) == {**B5, "answer_prompt": "v2", "empty_fix": True,
                                                "notes_mode": "sessions+ranked", "notes_k": 20}
    # the lexical fallback and search are unchanged from alpha 1: exactly B5
    assert asdict(defaults.FAST_B_CONFIG) == {**B5, "answer_prompt": "v1", "empty_fix": False, "notes_mode": "sessions",
                                              "notes_k": 0}
    assert defaults.FAST_B_CONFIG == FastConfig(**B5)


def test_config_id_of_an_alpha_1_config_is_unchanged_and_alpha_2_differs():
    import hashlib
    import json
    legacy = hashlib.sha256(json.dumps(B5, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
    assert FastConfig(**B5).config_id() == legacy
    assert defaults.FAST_B_CONFIG.config_id() == legacy
    assert defaults.FAST_CONFIG.config_id() != legacy != defaults.FAST_MAX_CONFIG.config_id()
    assert defaults.FAST_CONFIG.config_id() != defaults.FAST_MAX_CONFIG.config_id()


def test_lexical_fallback_is_b5_knobs_with_notes_off(tmp_path):
    lex = FROZEN["FAST-B-lex"]["config"]
    assert lex == knobs(replace(defaults.FAST_B_CONFIG, notes=False))
    m = Memory(path=str(tmp_path / "d.db"), embedder=HashEmbedder())
    assert m.fast_config is defaults.FAST_CONFIG and m.fast_b_config == defaults.FAST_B_CONFIG
    assert m.fast_max_config is defaults.FAST_MAX_CONFIG
    m.close()
