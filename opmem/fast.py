"""FAST-A, FAST-B and FAST-B-lex (docs/FAST_DESIGNS.md): the product's `fast` code path.

FAST-A  retrieve over rounds and write-time notes, read the candidates in one parallel batch, fault in the rounds linked
        to what was pinned in one more parallel batch, answer. At most 3 model steps in a row.
FAST-B  retrieve seeds, expand through the skeleton index with no model, answer; one more answer only when the reply
        ends with a MISSING line. At most 2 model steps in a row. FAST-B-lex is FAST-B on a lexical view, notes off.

The read prompt, the exact-pin rule, the lookup caps, `answer()` and `fmt_origins` are opmem.deep's, reused rather than
copied: the model replies of a parallel batch are replayed through `deep.Memory.read` (a scripted Run), which parses
them and applies the exact-pin rule. A fast design never retries a model call; an unparseable read reply is salvaged.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace

from .deep import WHO, Memory, Run, answer, fmt_origins
from .itemview import FANOUT_CAP, ItemView, Retrieval
from .llm import ChatModel, parse_json
from .text import mentions, normalize_key
from .trace import Trace
from .writetime import salvage_lists

RANGES = {"n_candidates": (5, 20), "read_batch": (2, 10), "fault_limit": (0, 12), "hop_limit": (1, 2),
          "evidence_cap": (10, 20), "read_max_tokens": (512, 3072), "notes_k": (0, 60)}
NOTES_MODES = ("sessions", "ranked", "sessions+ranked")
ANSWER_PROMPT_VERSIONS = ("v1", "v2")
MISSING_INSTRUCTION = ('If the excerpts do not contain what you need, add a last line "MISSING: <the one name or '
                       'thing you would look up>".')
# Alpha 2 answer prompt, verbatim from the frozen alpha-2 configuration of the research code. "v1" is
# opmem.deep.ANSWER_SYSTEM, the speed test's prompt.
ANSWER_PROMPTS = {
    "v2": """You answer a question about a long conversation history ({who}). You see excerpts of that history, each with its session date, and may see notes written when each session was stored. Use only these excerpts and notes.
{now}
When statements conflict, the most recent one is what holds now. For questions about time, work from the session dates.
If the history does not contain what the question asks for, say that the history does not mention it. If the question asks what is likely, what someone would do, prefer or be, give your best inference from the history and say what it rests on. If it asks for a recommendation or advice, tailor it to the person's preferences and circumstances in the history.
Answer concisely. For counting, listing or date arithmetic, first list every relevant fact from all the excerpts and notes in one or two short lines, then give the answer.""",
}
_NO_NAME = {"", "none", "n/a", "na", "null", "unknown", "nothing", "no", "-"}
_MISSING_LINE = re.compile(r"^[ \t>*_`]*MISSING[ \t*_`]*:(.*)$", re.I | re.M)
_MISSING_TAIL = re.compile(r"\bMISSING[ \t*_`]*:(.*)$")   # last non-empty line, not at its start; case-sensitive (lowercase "missing:" is prose)


@dataclass(frozen=True)
class FastConfig:
    """The tunable knobs of the speed test (docs/BENCHMARKS.md); a value outside its allowed range is refused.

    The last four knobs are alpha 2's (answer_prompt, empty_fix, notes_mode, notes_k). Their DEFAULTS are alpha 1's
    behaviour, so a configuration without them (the frozen B5 of the speed test) runs exactly as it did: the v1 answer
    prompt, no empty-answer fix, every note of the shown rounds' sessions. The library's alpha-2 settings are set
    explicitly in `opmem.defaults`."""
    n_candidates: int = 10
    read_batch: int = 5
    fault_limit: int = 6
    hop_limit: int = 2
    evidence_cap: int = 15
    notes: bool = True
    read_max_tokens: int = 2048
    answer_prompt: str = "v1"
    empty_fix: bool = False
    notes_mode: str = "sessions"
    notes_k: int = 0

    def __post_init__(self) -> None:
        for name, (lo, hi) in RANGES.items():
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
                raise ValueError(f"FastConfig.{name} must be an int in {lo}..{hi}, got {v!r}")
        if not isinstance(self.notes, bool):
            raise ValueError(f"FastConfig.notes must be a bool, got {self.notes!r}")
        if not isinstance(self.empty_fix, bool):
            raise ValueError(f"FastConfig.empty_fix must be a bool, got {self.empty_fix!r}")
        if self.answer_prompt not in ANSWER_PROMPT_VERSIONS:
            raise ValueError(f"FastConfig.answer_prompt must be one of {ANSWER_PROMPT_VERSIONS}, got {self.answer_prompt!r}")
        if self.notes_mode not in NOTES_MODES:
            raise ValueError(f"FastConfig.notes_mode must be one of {NOTES_MODES}, got {self.notes_mode!r}")
        if self.notes and self.notes_mode != "sessions" and self.notes_k == 0:
            raise ValueError(f"FastConfig.notes_mode {self.notes_mode!r} needs notes_k > 0 (it would show no ranked notes)")

    def config_id(self) -> str:
        """Short stable hash of the knobs. An alpha-2 knob at its alpha-1 default is left out, so the id of a
        configuration that does not use alpha 2 is the id it had in the speed test."""
        d = asdict(self)
        for k, v in _ALPHA1_DEFAULTS.items():
            if d[k] == v:
                del d[k]
        s = json.dumps(d, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


_ALPHA1_DEFAULTS = {"answer_prompt": "v1", "empty_fix": False, "notes_mode": "sessions", "notes_k": 0}


# ------------------------------------------------------------------ reading through deep.Memory


class _ScriptedRun(Run):
    """A Run whose `ask` makes no model call: it returns a prepared reply (and records what was asked), so that
    deep.Memory.read builds its message and parses and verifies a reply that was fetched elsewhere, in parallel.
    A parse retry gets an empty reply: a fast design never retries."""

    def __init__(self, item: dict, reply: str = "") -> None:
        super().__init__(None, item, Trace())
        self.reply = reply
        self.asked: list[tuple[str, str]] = []

    def ask(self, system: str, user: str, max_tokens: int, role: str, step: str) -> str:
        self.asked.append((system, user))
        return "" if role.endswith("_retry") else self.reply


def _read_messages(m: Memory, oids: list[int]) -> list[dict]:
    """The pilot's read message for these rounds given the memory's pins and looked-up phrases."""
    cap = _ScriptedRun(m.item, '{"pins": [], "lookups": [], "complete": false}')
    tmp = Memory(cap, m.ix)
    tmp.pins, tmp.looked = list(m.pins), list(m.looked)
    tmp.read(oids)
    system, user = cap.asked[0]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _salvaged(text: str) -> str:
    """A reply that does not parse, reduced to its complete `pins` elements (JSON text); unchanged if none."""
    if parse_json(text) is not None:
        return text
    pins = salvage_lists(text, ("pins",)).get("pins")
    return json.dumps({"pins": pins}) if pins else text


def _read_windows(m: Memory, chat: ChatModel, trace: Trace, windows: list[list[int]], max_tokens: int,
                  role: str, step: str) -> None:
    """Read the windows in ONE parallel batch (one model step) and fold the replies into `m` in window order."""
    reqs = [(_read_messages(m, w), max_tokens, role) for w in windows]
    for w, res in zip(windows, trace.parallel(chat, reqs, step)):
        m.r.reply = _salvaged(res.text)
        m.read(w, role=role, step=step)


def _windows(oids: list[int], size: int) -> list[list[int]]:
    return [oids[i:i + size] for i in range(0, len(oids), size)]


def _evidence(m: Memory, cap: int) -> tuple[str, list[int]]:
    """deep.Memory.evidence(), whose own cap is MAX_ANSWER_ORIGINS (20), with the cap lowered to `cap` rounds.
    Evidence selects the 20 best-pinned rounds by (-pins, -oid); the best `cap` of those are the best `cap` overall."""
    ev, oids = m.evidence()
    if len(oids) <= cap:
        return ev, oids
    cnt = {o: sum(p["oid"] == o for p in m.pins) for o in oids}
    keep = set(sorted(oids, key=lambda o: (-cnt[o], -o))[:cap])
    saved = m.pins
    m.pins = [p for p in saved if p["oid"] in keep]
    try:
        return m.evidence()
    finally:
        m.pins = saved


def _note_ids(view: ItemView, cfg: FastConfig, ret: Retrieval, shown: list[int]) -> list[int]:
    """The notes to show. "sessions": every note of the sessions the shown rounds belong to (alpha 1). "ranked": the
    `notes_k` notes ranked highest for the question by the unit retrieval, from any session. "sessions+ranked": the
    sessions' notes plus the `notes_k` best-ranked notes that are not among them (as in the
    benchmarked research code). Ids are in history order. Uses the retrieval already made for the question: no model call, no extra retrieval."""
    if not cfg.notes:
        return []
    if cfg.notes_mode == "sessions":
        return view.notes_for(shown)
    base = view.notes_for(shown) if cfg.notes_mode.startswith("sessions") else []
    n, have = view.n_rounds, set(base)
    ranked = [u - n for u in ret.unit_order if u >= n and (u - n) not in have][:cfg.notes_k]   # ranked notes of other sessions
    return sorted(have | set(ranked))


def _with_notes(view: ItemView, cfg: FastConfig, ret: Retrieval, evidence: str,
                shown: list[int]) -> tuple[str, list[int]]:
    ids = _note_ids(view, cfg, ret, shown)
    block = view.format_notes(ids)
    return (evidence + "\n\n" + block if block else evidence), ids


def _check(view: ItemView, cfg: FastConfig) -> None:
    if view.mode == "model" and cfg.notes != view.notes_requested:
        raise ValueError(f"cfg.notes={cfg.notes} but the view was built with notes={view.notes_requested}")


def _bound(trace: Trace, limit: int) -> None:
    if trace.model_steps_in_a_row > limit:
        raise RuntimeError(f"{trace.model_steps_in_a_row} model steps in a row, the design allows {limit}")


# ------------------------------------------------------------------ FAST-A


def _fault_keys(view: ItemView, m: Memory) -> set[str]:
    """Skeleton keys of the pinned rounds that occur in an exact pin, plus the reads' lookups resolved to keys."""
    keys: set[str] = set()
    for p in m.pins:
        if p["exact"]:
            keys |= {k for k in view.skeletons[p["oid"]] if mentions(p["quote"], k)}
    for ph in m.queue:
        keys |= set(view.fuzzy_keys(ph))
    common = max(8, view.n_rounds // 8)                         # the _expand rule: too common to follow
    return {k for k in keys if len(view.entity_index[k]) <= common}


def run_fast_a(view: ItemView, chat: ChatModel, trace: Trace, cfg: FastConfig) -> dict:
    """FAST-A. The alpha-2 answer changes (answer_prompt "v2", empty_fix) belong to FAST-B only: refused here."""
    if cfg.answer_prompt != "v1" or cfg.empty_fix:
        raise ValueError("FAST-A supports only answer_prompt='v1' and empty_fix=False (alpha 2 changes FAST-B)")
    _check(view, cfg)
    item = view.item
    with trace.step("retrieve"):
        ret = view.retrieve(item["question"])
        cands = view.candidate_rounds(ret, cfg.n_candidates)
    m = Memory(_ScriptedRun(item), view.round_ix)
    with trace.step("read"):
        _read_windows(m, chat, trace, _windows(cands, cfg.read_batch), cfg.read_max_tokens, "read", "read")
    with trace.step("fault"):
        fault: list[int] = []
        if cfg.fault_limit:
            fault = view.linked_rounds(_fault_keys(view, m), m.read_oids, ret.round_scores, cfg.fault_limit)
        m.looked += m.queue                                    # the phrases issued; the reads may not add new ones
        m.queue = []
        m.fault_oids = list(fault)
        _read_windows(m, chat, trace, _windows(fault, cfg.read_batch), cfg.read_max_tokens, "fault_read", "fault")
    fallback = not m.pins
    if fallback:
        shown = sorted(cands[:cfg.evidence_cap])
        ev = fmt_origins(item, shown)
    else:
        ev, shown = _evidence(m, cfg.evidence_cap)
    ev, note_ids = _with_notes(view, cfg, ret, ev, shown)
    with trace.step("answer"):
        pred = answer(Run(chat, item, trace), ev)
    _bound(trace, 3)
    return {"prediction": pred, "evidence_ids": shown, "pins": m.pins, "fault_ids": m.fault_oids, "seed_ids": cands,
            "missing": "", "second_call_used": False, "fallback": fallback, "pins_rejected": m.n_rejected,
            "notes_shown": note_ids}


# ------------------------------------------------------------------ FAST-B


class _AnswerRun(Run):
    """A Run whose answer call carries the MISSING instruction after ANSWER_SYSTEM."""

    def ask(self, system: str, user: str, max_tokens: int, role: str, step: str) -> str:
        return super().ask(system + "\n" + MISSING_INSTRUCTION, user, max_tokens, role, step)


class _PromptRun(Run):
    """A Run whose answer system prompt is ANSWER_PROMPTS[prompt] (filled as deep.answer fills ANSWER_SYSTEM), with the
    MISSING instruction after it when `missing`."""

    def __init__(self, chat: ChatModel, item: dict, trace: Trace, prompt: str, missing: bool) -> None:
        super().__init__(chat, item, trace)
        self.prompt, self.missing = prompt, missing

    def ask(self, system: str, user: str, max_tokens: int, role: str, step: str) -> str:
        it = self.item
        now = (f"The question is asked on {it['question_date']}." if it["bench"] == "longmemeval"
               else f"The last session of the history is dated {it['question_date']}.")
        system = ANSWER_PROMPTS[self.prompt].format(who=WHO[it["bench"]], now=now)
        return super().ask(system + ("\n" + MISSING_INSTRUCTION if self.missing else ""), user, max_tokens, role, step)


def split_missing(text: str) -> tuple[str, str]:
    """(the reply without its MISSING marker, the name after it). The marker is a line starting with MISSING: (the last
    one counts) or, failing that, MISSING: at the end of the last non-empty line. The name is '' when absent or when
    its first word is in the no-name set (none, n/a, nothing, ...)."""
    found = _MISSING_LINE.findall(text)
    if found:
        raw, rest = found[-1], _MISSING_LINE.sub("", text).strip()
    else:
        lines = text.rstrip().split(chr(10))
        m = _MISSING_TAIL.search(lines[-1]) if lines else None
        if not m:
            return text.strip(), ""
        raw, rest = m.group(1), chr(10).join(lines[:-1] + [lines[-1][:m.start()]]).strip()
    name = raw.strip().strip("\"'<>[]().*_` ").strip()
    words = normalize_key(name).split()
    if not words or words[0] in _NO_NAME or normalize_key(name) in _NO_NAME:
        name = ""
    return rest, name


def run_fast_b(view: ItemView, chat: ChatModel, trace: Trace, cfg: FastConfig) -> dict:
    _check(view, cfg)
    item = view.item
    cap = cfg.evidence_cap
    with trace.step("retrieve"):
        ret = view.retrieve(item["question"])
        seeds = view.seed_rounds(ret, cfg.n_candidates)
        qkeys = view.question_keys(item["question"])
        cand = view.expand(qkeys, seeds, ret.round_scores, cfg.hop_limit)
        shown = sorted(view.rank(cand, ret.round_scores, qkeys)[:cap])
    ev, note_ids = _with_notes(view, cfg, ret, fmt_origins(item, shown), shown)
    v1 = cfg.answer_prompt == "v1"
    r = _AnswerRun(chat, item, trace) if v1 else _PromptRun(chat, item, trace, cfg.answer_prompt, True)
    with trace.step("answer"):
        text = answer(r, ev)
    pred, missing = split_missing(text)
    second = False
    if missing:
        with trace.step("refault"):
            mkeys = view.fuzzy_keys(missing)
            new = view.linked_rounds(mkeys, set(shown), ret.round_scores, FANOUT_CAP)
            for o in new:
                cand.setdefault(o, 1)
            shown2 = sorted(view.rank(cand, ret.round_scores, sorted(set(qkeys) | set(mkeys)))[:cap])
        if new:                                                 # nothing new to show: no second call
            shown = shown2
            ev, note_ids = _with_notes(view, cfg, ret, fmt_origins(item, shown), shown)
            with trace.step("answer"):
                text2 = answer(r, ev)
            second = True
            pred2 = split_missing(text2)[0]
            pred = pred2 or pred                                # an empty second reply does not replace the first
    fix = None
    if cfg.empty_fix and not pred.strip():
        # The whole reply was a MISSING line. Never a third step: the plain re-answer (same evidence, no MISSING
        # instruction) happens only when no second call was made; then a fixed sentence rather than "".
        if not second:
            with trace.step("answer"):
                plain = Run(chat, item, trace) if v1 else _PromptRun(chat, item, trace, cfg.answer_prompt, False)
                pred = answer(plain, ev)
            fix = "plain_reanswer"
        if not pred.strip():
            pred = f"The history does not mention {missing}." if missing else "The history does not mention it."
            fix = (fix or "") + "+not_mentioned"
    _bound(trace, 2)
    return {"prediction": pred, "evidence_ids": shown, "pins": [], "fault_ids": [], "seed_ids": seeds,
            "missing": missing, "second_call_used": second, "fallback": False, "pins_rejected": 0,
            "notes_shown": note_ids, "empty_fix": fix}


def run_fast_b_lex(view: ItemView, chat: ChatModel, trace: Trace, cfg: FastConfig) -> dict:
    """FAST-B on a lexical view (opmem.itemview mode 'lex'), notes off, FAST-B's knobs otherwise."""
    if view.mode != "lex" or view.notes_on:
        raise ValueError("FAST-B-lex needs a lexical view without notes")
    return run_fast_b(view, chat, trace, replace(cfg, notes=False))
