"""Prompts and results of the frozen B5 configuration (FastConfig built from the frozen speed_configs.yaml, no alpha-2
keys), captured with the code before alpha 2 (identical to the frozen speed-test code path). tests/opmem/test_alpha2.py asserts
the current code reproduces them exactly; `python -m tests.opmem.b5_snapshot` rewrites the fixture (only do that with
the alpha-1 code)."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from opmem.embed import HashEmbedder
from opmem.fast import FastConfig, run_fast_b, run_fast_b_lex
from opmem.itemview import ItemView
from opmem.llm import FakeChat
from opmem.trace import Trace

from .test_fast import make_item, make_view

FIXTURE = Path(__file__).parent / "fixtures" / "b5_prompts.json"
FROZEN = Path(__file__).resolve().parent / "fixtures" / "frozen_speed_configs.yaml"


def b5() -> dict:
    return yaml.safe_load(FROZEN.read_text(encoding="utf-8"))["FAST-B"]["config"]


def _run(runner, view, answers):
    it = iter(answers)
    chat = FakeChat(lambda msgs, mt, role: next(it))
    rec = runner(view, chat, Trace(), FastConfig(**b5()))
    rec = {k: v for k, v in rec.items() if k != "empty_fix"}
    return {"calls": [[m, mt, role] for m, mt, role in chat.calls], "result": json.loads(json.dumps(rec, default=str))}


def capture() -> dict:
    out = {}
    _, view = make_view()
    out["plain"] = _run(run_fast_b, view, ["The Zorblax."])
    out["missing_second"] = _run(run_fast_b, view, ["It was a Zorblax.\nMISSING: Quantaro", "Paid.\nMISSING: none"])
    out["only_missing"] = _run(run_fast_b, view, ["MISSING: Quantaro", "Paid."])
    lex = ItemView.build(make_item(), None, HashEmbedder(), "lex")
    out["lex"] = _run(run_fast_b_lex, lex, ["lexical answer"])
    return out


if __name__ == "__main__":
    FIXTURE.parent.mkdir(exist_ok=True)
    FIXTURE.write_text(json.dumps(capture(), indent=1, sort_keys=True), encoding="utf-8")
