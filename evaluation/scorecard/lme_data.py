"""Benchmark loaders for the scorecard drivers. Every item becomes:
{item_id, bench, qtype, question, question_date, answer, abstention, origins: [{oid, sid, date, text}]}
Origins are in chronological order (the benchmarks' session order). The question never sees gold fields; `gold_sids`
(LongMemEval answer_session_ids, LoCoMo evidence sessions) is kept only for diagnostics after a run.

The data files are not shipped: download them yourself (see evaluation/data/README.md) and pass their paths.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

LOCOMO_TURNS_PER_ORIGIN = 4


def load_longmemeval(path: str | Path) -> list[dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    items = []
    for e in d:
        origins = []
        sess = sorted(zip(e["haystack_dates"], e["haystack_session_ids"], e["haystack_sessions"]), key=lambda x: x[0])
        # Raw session ids leak the answer (every evidence session id starts with "answer_"), so systems only ever see
        # an opaque chronological label S1, S2, ...; gold_sids are mapped to the same labels for diagnostics.
        label = {str(sid): f"S{k + 1}" for k, (_, sid, _) in enumerate(sess)}
        for date, sid, turns in sess:
            sid = label[str(sid)]
            i = 0
            while i < len(turns):                       # a round: a user turn plus the assistant reply that follows
                block = [turns[i]]
                if turns[i]["role"] == "user" and i + 1 < len(turns) and turns[i + 1]["role"] == "assistant":
                    block.append(turns[i + 1])
                i += len(block)
                text = "\n".join(f"{t['role'].capitalize()}: {t['content'].strip()}" for t in block)
                origins.append({"oid": len(origins), "sid": str(sid), "date": date, "text": text})
        items.append({"item_id": e["question_id"], "bench": "longmemeval", "qtype": e["question_type"],
                      "question": e["question"], "question_date": e["question_date"], "answer": str(e["answer"]),
                      "abstention": "_abs" in e["question_id"], "origins": origins,
                      "gold_sids": [label[str(s)] for s in e.get("answer_session_ids", []) if str(s) in label]})
    return items


def load_locomo(path: str | Path) -> list[dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    items = []
    for conv in d:
        c = conv["conversation"]
        nums = sorted(int(m.group(1)) for k in c for m in [re.fullmatch(r"session_(\d+)", k)] if m)
        origins, dia2sid = [], {}
        last_date = ""
        for n in nums:
            turns, date = c[f"session_{n}"], c.get(f"session_{n}_date_time", "")
            last_date = date or last_date
            for i in range(0, len(turns), LOCOMO_TURNS_PER_ORIGIN):
                block = turns[i:i + LOCOMO_TURNS_PER_ORIGIN]
                lines = []
                for t in block:
                    dia2sid[t["dia_id"]] = f"S{n}"
                    line = f"{t['speaker']}: {t['text']}"
                    if t.get("blip_caption"):
                        line += f" [shares a photo: {t['blip_caption']}]"
                    lines.append(line)
                origins.append({"oid": len(origins), "sid": f"S{n}", "date": date, "text": "\n".join(lines)})
        for j, q in enumerate(conv["qa"]):
            if q.get("category") == 5:                  # adversarial: excluded, as in mem0's evaluation
                continue
            ev = q.get("evidence") or []
            items.append({"item_id": f"{conv['sample_id']}-q{j}", "bench": "locomo", "qtype": f"cat{q['category']}",
                          "question": q["question"], "question_date": last_date, "answer": str(q.get("answer", "")),
                          "abstention": False, "origins": origins, "conv_id": conv["sample_id"],
                          "gold_sids": sorted({dia2sid.get(x.strip(), "") for x in ev} - {""})})
    return items
