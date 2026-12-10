"""RAG and OPM-R (the product's `deep` mode), ported from the pilot's opm/systems.py (2026-11-10).

Every system ends in the same answer call (same model, same prompt); only the evidence differs.
RAG    hybrid top-k origins, chronological, one model call.
OPM-R  Origin-Paged Memory, retrieval-first: the controller reads the RAG candidates, pins exact quotes and names
       follow-up lookups; each lookup page-faults origins that mention it (whole store), which are read in turn
       (fixpoint, bounded). The answer sees the pinned origins in full plus the pinned quotes.

What differs from the pilot, and nothing else:
- One injected ChatModel serves the answerer and controller roles (Gemma 4 E4B on vLLM in the speed test); the
  pilot's two OpenRouter models (Sonnet 5.5, Haiku 5.5), the `reasoning` parameter, per-call dollar accounting and the
  response cache are gone. Temperature is the model object's.
- Calls go through `Trace` (opmem.trace) instead of the pilot's `Run`: roles answer, read, read_retry, fault_read and
  fault_read_retry; steps retrieve, read, fault and answer (the pilot's event log is kept as `Run.events`).
- The index is opmem.index.ItemIndex with an injected embedder (fastembed bge-small instead of sentence-transformers).
- FC and OPM-S are not ported. `run_item` returns the answer fields only; timing and token accounting live in the Trace.
Prompts, constants, the parse-retry, the exact-pin rule, the pin and lookup caps and the no-pins fallback are verbatim.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .index import ItemIndex
from .llm import ChatModel, parse_json
from .text import find_exact, normalize_key
from .trace import Trace

ANSWER_MAX_TOKENS = 2048
READ_MAX_TOKENS = 3072

K_RAG = 10
READ_WINDOW = 5          # origins per controller read call (OPM-R)
MAX_FAULT_ORIGINS = 12   # origins paged in by faults per question
MAX_LOOKUPS = 8          # distinct lookup phrases per question
FAULT_TOP = 3            # origins per lookup
MAX_ANSWER_ORIGINS = 20

ANSWER_SYSTEM = """You answer a question about a long conversation history ({who}). You see excerpts of that history, each with its session date. Use only these excerpts.
{now}
When statements conflict, the most recent one is what holds now. For questions about time, work from the session dates.
If the excerpts do not contain the information needed, say that the history does not mention it.
Answer concisely. For counting, listing or date arithmetic, first list the relevant facts in one or two short lines, then give the answer."""

WHO = {"longmemeval": "a user's past chat sessions with an AI assistant; \"I\" and \"my\" in the question refer to the user",
       "locomo": "multi-session chats between two people"}

READ_SYSTEM = """You are the reading module of a memory system. Someone asks a question about a long conversation history ({who}). You see the question, the evidence pinned so far, the phrases already looked up, and some excerpts of the history (each with an id and a date).
1. Pin every sentence in the shown excerpts that the question may need: facts, events, preferences, names, numbers, dates, and statements that update or contradict earlier ones. Copy each quote exactly, character for character, from the excerpt (one to three sentences, no ellipses). If the question counts or lists things across the history, pin every instance you see.
2. List follow-up lookups: short phrases (2-5 words, worded as the history would word them: a name, an object, an event, a topic) that the question depends on and that other parts of the history may also mention, such as something a pinned fact links to, an earlier or later mention of the same thing, or other instances of what is being counted. Do not repeat phrases already looked up. Give none if nothing else is needed.
3. Set "complete" to true only if the pinned evidence, old and new together, fully answers the question and no other part of the history could change the answer.
Reply with one JSON object and nothing else:
{{"pins": [{{"id": <excerpt id>, "quote": "<exact text>"}}], "lookups": ["<phrase>"], "complete": <true|false>}}"""


@dataclass
class Run:
    """One question's context: the chat model, the item, the trace and the event log."""
    chat: ChatModel
    item: dict
    trace: Trace
    events: list[dict] = field(default_factory=list)

    def ask(self, system: str, user: str, max_tokens: int, role: str, step: str) -> str:
        out = self.trace.call(self.chat, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                              max_tokens, role, step)
        if not out.text.strip():
            self.log("empty_reply", role=role, finish_reason=out.finish_reason)
        return out.text

    def log(self, action: str, **kw) -> None:
        self.events.append({"action": action, **kw})


def fmt_origins(item: dict, oids: list[int]) -> str:
    o = item["origins"]
    return "\n\n".join(f'<excerpt id="{i}" date="{o[i]["date"]}" session="{o[i]["sid"]}">\n{o[i]["text"]}\n</excerpt>'
                       for i in sorted(set(oids)))


def answer(r: Run, evidence: str) -> str:
    it = r.item
    now = (f"The question is asked on {it['question_date']}." if it["bench"] == "longmemeval"
           else f"The last session of the history is dated {it['question_date']}.")
    sys_ = ANSWER_SYSTEM.format(who=WHO[it["bench"]], now=now)
    return r.ask(sys_, f"History excerpts:\n\n{evidence}\n\nQuestion: {it['question']}", ANSWER_MAX_TOKENS,
                 "answer", "answer").strip()


# ------------------------------------------------------------------ baselines


def run_rag(r: Run, ix: ItemIndex) -> dict:
    with r.trace.step("retrieve"):
        top = ix.hybrid(r.item["question"])[:K_RAG]
    r.log("retrieve", oids=top)
    with r.trace.step("answer"):
        pred = answer(r, fmt_origins(r.item, top))
    return {"prediction": pred, "evidence_oids": sorted(top)}


# ------------------------------------------------------------------ OPM


class Memory:
    def __init__(self, r: Run, ix: ItemIndex):
        self.r, self.ix, self.item = r, ix, r.item
        self.pins: list[dict] = []
        self.looked: list[str] = []          # normalized lookup phrases already issued
        self.queue: list[str] = []
        self.read_oids: set[int] = set()
        self.fault_oids: list[int] = []
        self.complete = False
        self.n_rejected = 0

    def pinned_oids(self) -> list[int]:
        return sorted({p["oid"] for p in self.pins})

    def read(self, oids: list[int], role: str = "read", step: str = "read"):
        it = self.item
        shown_pins = [p for p in self.pins if p["exact"]][-40:]
        ev = "\n".join(f'- ({it["origins"][p["oid"]]["date"]}, excerpt {p["oid"]}) "{p["quote"]}"' for p in shown_pins) or "(none)"
        user = (f"Question (asked {it['question_date']}): {it['question']}\n\nPhrases already looked up: "
                f"{'; '.join(self.looked) or '(none)'}\n\nPinned so far:\n{ev}\n\nExcerpts:\n\n{fmt_origins(it, oids)}")
        sys_ = READ_SYSTEM.format(who=WHO[it["bench"]])
        text = self.r.ask(sys_, user, READ_MAX_TOKENS, role, step)
        obj = parse_json(text)
        if obj is None:
            text = self.r.ask(sys_, user + "\n\nReply with one valid JSON object only.", READ_MAX_TOKENS,
                              role + "_retry", step)
            obj = parse_json(text) or {}
            if not obj:
                self.r.log("parse_error", head=text[:200])
        self.read_oids |= set(oids)
        n_new = 0
        pins_in = obj.get("pins") or []
        for p in (pins_in if isinstance(pins_in, list) else []):
            try:
                o = int(p.get("id"))
            except (TypeError, ValueError, AttributeError):
                continue
            q = str(p.get("quote") or "")
            if o not in oids:
                continue
            sp = find_exact(q, it["origins"][o]["text"])
            if sp is None:                                  # exact-pin rule; a near-miss quote still marks the origin
                self.n_rejected += 1
                q = q[:300]
            else:
                q = it["origins"][o]["text"][sp[0]:sp[1]]
            if not any(x["oid"] == o and x["quote"] == q for x in self.pins):
                self.pins.append({"oid": o, "quote": q, "exact": sp is not None})
                n_new += 1
        lks = obj.get("lookups") or []
        for ph in (lks if isinstance(lks, list) else []):
            k = normalize_key(str(ph))
            if k and k not in self.looked and k not in self.queue and len(self.looked) + len(self.queue) < MAX_LOOKUPS:
                self.queue.append(k)
        self.complete = bool(obj.get("complete"))
        self.r.log("read", oids=oids, new_pins=n_new, queue=list(self.queue), complete=self.complete)

    def fault_fixpoint(self, exclude_fn):
        while self.queue and len(self.fault_oids) < MAX_FAULT_ORIGINS:
            ph = self.queue.pop(0)
            self.looked.append(ph)
            got = self.ix.lookup(ph, self.item["question"], exclude=exclude_fn(), top=FAULT_TOP)
            got = got[: MAX_FAULT_ORIGINS - len(self.fault_oids)]
            self.r.log("fault", phrase=ph, oids=got)
            if not got:
                continue
            self.fault_oids += got
            self.read(got, role="fault_read", step="fault")

    def evidence(self) -> tuple[str, list[int]]:
        oids = self.pinned_oids()
        if len(oids) > MAX_ANSWER_ORIGINS:                  # keep the origins with the most pins, then the latest
            cnt = {o: sum(p["oid"] == o for p in self.pins) for o in oids}
            oids = sorted(sorted(oids, key=lambda o: (-cnt[o], -o))[:MAX_ANSWER_ORIGINS])
        it = self.item
        # only verified (exact) quotes are shown as statements; a non-exact pin still selects its origin
        quotes = "\n".join(f'- ({it["origins"][p["oid"]]["date"]}, excerpt {p["oid"]}) "{p["quote"]}"'
                           for p in sorted(self.pins, key=lambda p: p["oid"]) if p["oid"] in oids and p["exact"])
        quotes = quotes or "(none verified)"
        return f"{fmt_origins(it, oids)}\n\nKey statements pinned from these excerpts:\n{quotes}", oids


def run_opm_r(r: Run, ix: ItemIndex) -> dict:
    m = Memory(r, ix)
    with r.trace.step("retrieve"):
        cands = ix.hybrid(r.item["question"])[:K_RAG]
    r.log("retrieve", oids=cands)
    with r.trace.step("read"):
        for i in range(0, len(cands), READ_WINDOW):
            m.read(sorted(cands[i:i + READ_WINDOW]))
    with r.trace.step("fault"):
        m.fault_fixpoint(exclude_fn=lambda: m.read_oids)
    fallback = not m.pins
    if fallback:
        r.log("fallback_no_pins")
        ev, oids = fmt_origins(r.item, cands), sorted(cands)
    else:
        ev, oids = m.evidence()
    with r.trace.step("answer"):
        pred = answer(r, ev)
    return {"prediction": pred, "evidence_oids": oids, "pins": m.pins, "fault_oids": m.fault_oids,
            "lookups": m.looked, "fallback": fallback, "pins_rejected": m.n_rejected}


SYSTEMS = {"RAG": run_rag, "OPM-R": run_opm_r}


def run_item(chat: ChatModel, system: str, item: dict, ix: ItemIndex, trace: Trace | None = None) -> dict:
    """Run one system on one item. Returns the answer fields plus `events`; `trace` (created if not given) holds
    the calls, steps and timing. Errors propagate: the caller decides about retries."""
    r = Run(chat, item, trace or Trace())
    rec = SYSTEMS[system](r, ix)
    rec["events"] = r.events
    return rec
