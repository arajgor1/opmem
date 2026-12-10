"""Library defaults: the speed test's selection (alpha 1) plus alpha 2's changes (the frozen alpha-2 configuration).

The speed test (2026-12-08; docs/BENCHMARKS.md) passed its gate and selected FAST-B with configuration B5
(the frozen speed-test configuration, fixed before the test run): n_candidates 10, read_batch 5, fault_limit 6,
hop_limit 2, evidence_cap 11, notes on, read_max_tokens 2048. Those seven knobs are unchanged here.
Alpha 2 adds, for a model view only (`ask(mode="fast")` and `ask(mode="fast-max")`): the v2 answer prompt, the
empty-answer fix, and notes ranked for the question instead of every note of the shown rounds' sessions (the 30 best
ranked; for fast-max the sessions' notes plus the 20 best of the others). The lexical fallback and search are unchanged.
A FastConfig written without the alpha-2 keys (the frozen B5) still means
alpha 1. Write-time prompt version: write-v2 (model-written notes) or host-v1 (notes written by the host model).
"""
from __future__ import annotations

from .fast import FastConfig

FAST_DESIGN = "FAST-B"            # "FAST-A" or "FAST-B"; the lexical fallback is always FAST-B-lex
_B5 = dict(n_candidates=10, read_batch=5, fault_limit=6, hop_limit=2, evidence_cap=11, notes=True,
           read_max_tokens=2048)
_ALPHA2 = dict(answer_prompt="v2", empty_fix=True)
FAST_CONFIG = FastConfig(**_B5, **_ALPHA2, notes_mode="ranked", notes_k=30)               # ask(mode="fast"), model view
FAST_MAX_CONFIG = FastConfig(**_B5, **_ALPHA2, notes_mode="sessions+ranked", notes_k=20)  # ask(mode="fast-max")
# The lexical fallback (FAST-B-lex, which forces notes off) and search(mode="fast"): unchanged from alpha 1, exactly the
# frozen B5 knobs (v1 prompt, no empty-answer fix, notes_mode "sessions").
FAST_B_CONFIG = FastConfig(**_B5)
EMBEDDER = "BAAI/bge-small-en-v1.5"
DEFAULT_PATH = "~/.opmem/default.db"
DEFAULT_USER = "default"
