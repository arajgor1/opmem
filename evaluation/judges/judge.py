"""Key-free LLM judge runner for the scorecard.

  python -m evaluation.judges.judge judge_in.jsonl --judge primary --model <model> --base-url <url> \\
      --api-key-env <ENV_VAR_NAME> --request-extra evaluation/judges/settings_primary.json [--max-usd 1.0]

Reads judge-input records {id, bench, qtype, abstention, question, answer, prediction, status} (made by
`python -m evaluation.scorecard.summarize export-judge`; BEAM records also carry `rubric`, a list of strings) and writes
`<input stem without .judge_in>.labels.<judge>.jsonl`, one record per item:
  LongMemEval, LoCoMo: {id, label (bool), reply, parse_error, skipped}
  BEAM:                {id, label (null), score (0..1), rubric_scores, parse_errors[, tau_norm]}
A record whose `status` is not "ok" is labelled wrong without a model call. Finished ids are skipped, so a rerun resumes.

The endpoint is any OpenAI-compatible server (opmem.llm.OpenAIChat, temperature 0). The key is only ever read from the
environment variable NAMED by --api-key-env; it is never an argument, never stored and never logged. Prompts are the
benchmarks' own (evaluation/judges/prompts_*.py); the judge model is the only thing that differs from the originals.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import prompts_beam, prompts_locomo, prompts_longmemeval

LME_MAX_TOKENS, LOCOMO_MAX_TOKENS, BEAM_MAX_TOKENS, EQ_MAX_TOKENS = 10, 200, 600, 20
JSON_OBJECT = {"response_format": {"type": "json_object"}}


class SpendCapReached(RuntimeError):
    """The judge's logged (endpoint-reported) spend reached --max-usd; nothing further is called."""


class Spend:
    """Thread-safe spend counter over the endpoint's reported per-call cost (calls that report none count as 0)."""

    def __init__(self, cap: float | None) -> None:
        self.cap, self.usd, self.calls, self._lock = cap, 0.0, 0, threading.Lock()

    def check(self) -> None:
        if self.cap is not None and self.usd >= self.cap:
            raise SpendCapReached(f"judge spend {self.usd:.4f} USD reached the cap of {self.cap} USD")

    def add(self, usd: float | None) -> None:
        with self._lock:
            self.calls += 1
            self.usd += usd or 0.0


class CountedChat:
    """Wraps a chat model: checks the cap before each call and adds the reported cost after it."""

    def __init__(self, inner: Any, spend: Spend) -> None:
        self.inner, self.spend = inner, spend

    def chat(self, messages: list[dict], max_tokens: int, *, role: str = ""):
        self.spend.check()
        r = self.inner.chat(messages, max_tokens, role=role)
        self.spend.add(getattr(r, "cost", None))
        return r


def extract_json(text: str) -> str:
    """mem0.memory.utils.extract_json: the fenced block, else the outermost braces, else the text."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e != -1 and e > s:
        return text[s:e + 1]
    return text


def judge_lme(chat: Any, rec: dict) -> dict:
    r = chat.chat([{"role": "user", "content": prompts_longmemeval.prompt(rec)}], LME_MAX_TOKENS, role="judge")
    return {"label": "yes" in r.text.lower(), "reply": r.text.strip()[:20]}


def judge_locomo(json_chat: Any, rec: dict) -> dict:
    p = prompts_locomo.ACCURACY_PROMPT.format(question=rec["question"], gold_answer=rec["answer"],
                                              generated_answer=rec["prediction"])
    r = json_chat.chat([{"role": "user", "content": p}], LOCOMO_MAX_TOKENS, role="judge")
    try:
        label = json.loads(extract_json(r.text))["label"]
    except Exception:  # noqa: BLE001  unparseable: counted wrong (mem0's script would crash); flagged in the record
        return {"label": False, "reply": r.text[:200], "parse_error": True}
    return {"label": label == "CORRECT", "reply": str(label)[:20]}


def _score(text: str) -> float | None:
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, re.S)
    t = m.group(1) if m else t
    try:
        return float(json.loads(t)["score"])
    except Exception:  # noqa: BLE001  the official code falls back to json_repair; a regex stands in for it
        m = re.search(r'"score"\s*:\s*\[?\s*"?([01](?:\.\d+)?)', t)
        return float(m.group(1)) if m else None


def _equiv(chat: Any, a: str, b: str) -> bool:
    user = f"""First snippet: {a} \n
                       Second snippet: {b}
                    """
    r = chat.chat([{"role": "system", "content": prompts_beam.EQ_SYSTEM}, {"role": "user", "content": user}],
                  EQ_MAX_TOKENS, role="judge")
    return "yes" in r.text.lower()


def _tau(chat: Any, reference: list[str], response: str) -> float:
    """BEAM's event_ordering_score(align_type="llm")["tau_norm"] with the system list = response split on newlines.
    Needs scipy (`pip install scipy`)."""
    from scipy.stats import kendalltau
    used: set[int] = set()
    system_out = []
    for s in response.split("\n"):
        hit = next((i for i, r in enumerate(reference) if i not in used and _equiv(chat, r, s)), None)
        if hit is not None:
            system_out.append(reference[hit])
            used.add(hit)
        else:
            system_out.append(s)
    union = list(dict.fromkeys(reference + system_out))
    tie = len(union) + 1

    def rank(seq: list[str]) -> list[int]:
        r = {x: i + 1 for i, x in enumerate(seq)}
        return [r.get(u, tie) for u in union]
    tau_b, _ = kendalltau(rank(reference), rank(system_out), variant="b", method="auto")
    return (tau_b + 1) / 2 if tau_b is not None and not math.isnan(tau_b) else 0.0


def judge_beam(chat: Any, rec: dict) -> dict:
    scores, bad = [], 0
    for item in rec["rubric"]:
        p = prompts_beam.unified_llm_judge_base_prompt.replace("<rubric_item>", item).replace(
            "<llm_response>", rec["prediction"])
        s = _score(chat.chat([{"role": "user", "content": p}], BEAM_MAX_TOKENS, role="judge").text)
        bad += s is None
        scores.append(s or 0.0)
    res: dict = {"label": None, "rubric_scores": scores, "parse_errors": bad,
                 "score": sum(scores) / len(scores) if scores else 0.0}
    if rec.get("qtype") == "event_ordering":
        res["tau_norm"] = res["score"] = _tau(chat, rec["rubric"], rec["prediction"])
    return res


def judge_record(chat: Any, rec: dict, json_chat: Any = None) -> dict:
    """The judge's verdict on one judge-input record. `json_chat` (a chat sending response_format json_object) is used
    for LoCoMo; it defaults to `chat`."""
    if rec.get("status", "ok") != "ok":
        return {"label": False, "skipped": rec.get("status")}
    bench = {"lme": "longmemeval"}.get(rec["bench"], rec["bench"])
    if bench == "longmemeval":
        return judge_lme(chat, rec)
    if bench == "locomo":
        return judge_locomo(json_chat or chat, rec)
    if bench == "beam":
        return judge_beam(chat, rec)
    raise ValueError(f"unknown bench {rec['bench']!r}")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()] if path.exists() else []


def labels_path(judge_in: str | Path, judge: str) -> Path:
    src = Path(judge_in)
    stem = src.name[:-len(".judge_in.jsonl")] if src.name.endswith(".judge_in.jsonl") else src.stem
    return src.with_name(f"{stem}.labels.{judge}.jsonl")


def run(judge_in: str | Path, judge: str, chat: Any, json_chat: Any = None, workers: int = 8) -> dict:
    """Judge every record of `judge_in` that has no label yet; append one record per item to the labels file."""
    recs = read_jsonl(Path(judge_in))
    out = labels_path(judge_in, judge)
    done = {r["id"] for r in read_jsonl(out)}
    todo = [r for r in recs if r["id"] not in done]
    lock, stats = threading.Lock(), {"total": len(recs), "skipped_done": len(recs) - len(todo), "judged": 0,
                                     "stopped_by_cap": False, "errors": 0, "out": str(out)}

    def one(r: dict) -> None:
        if stats["stopped_by_cap"]:
            return
        try:
            j = judge_record(chat, r, json_chat)
        except SpendCapReached:
            stats["stopped_by_cap"] = True
            return
        except Exception:  # noqa: BLE001  a transport or endpoint error: no record, so the next run retries the item
            stats["errors"] += 1
            return
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r["id"], **j}, ensure_ascii=False) + "\n")
        stats["judged"] += 1

    with ThreadPoolExecutor(max(1, workers)) as ex:
        list(ex.map(one, todo))
    return stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("judge_in", help="judge-input JSONL (see summarize export-judge)")
    p.add_argument("--judge", default="primary", help="label of this judge in the output file name (primary, cross, ...)")
    p.add_argument("--base-url", default=os.environ.get("OPMEM_JUDGE_BASE_URL"), help="default: $OPMEM_JUDGE_BASE_URL")
    p.add_argument("--model", default=os.environ.get("OPMEM_JUDGE_MODEL"), help="default: $OPMEM_JUDGE_MODEL")
    p.add_argument("--api-key-env", help="NAME of the environment variable that holds the key (never the key)")
    p.add_argument("--request-extra", help="JSON file of extra request body settings (provider pin, reasoning off, usage)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-usd", type=float, help="stop when the endpoint-reported spend reaches this (checked per call)")
    return p


def main(argv: list[str] | None = None, *, chat: Any = None) -> dict:
    """`chat` is injected by tests; a real run builds the OpenAI-compatible client from the arguments."""
    a = build_parser().parse_args(argv)
    spend = Spend(a.max_usd)
    if chat is not None:
        plain, js = CountedChat(chat, spend), CountedChat(chat, spend)
    else:
        from opmem.llm import OpenAIChat
        if not a.base_url or not a.model:
            raise SystemExit("set --base-url and --model (or OPMEM_JUDGE_BASE_URL / OPMEM_JUDGE_MODEL)")
        if a.api_key_env and not os.environ.get(a.api_key_env):
            raise SystemExit(f"the environment variable named {a.api_key_env!r} is not set")
        extra = json.loads(Path(a.request_extra).read_text(encoding="utf-8")) if a.request_extra else {}
        plain = CountedChat(OpenAIChat(a.base_url, a.model, a.api_key_env, extra_body=extra or None), spend)
        js = CountedChat(OpenAIChat(a.base_url, a.model, a.api_key_env, extra_body={**extra, **JSON_OBJECT}), spend)
    stats = run(a.judge_in, a.judge, plain, js, a.workers)
    stats["spent_usd"], stats["calls"] = spend.usd, spend.calls
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()
