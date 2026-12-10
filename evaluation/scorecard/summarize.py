"""Judge-input export, paired differences and the living product scorecard table.

Commands
  export-judge  rows.jsonl -> judge-input JSONL in the record format of evaluation/judges/judge.py
                {id, bench, qtype, abstention, question, answer (gold), prediction, status}
  diff          paired accuracy difference of two judged files on their common ids (bootstrap 10,000 resamples, seed 0)
  table         a manifest of rows files -> one row per product mode, every cell carrying its source tag, optionally
                merged into an existing scorecard (`--existing`), written as Markdown and a JSON sidecar

A cell is only ever computed from rows of its own mode; a mode with no rows for a column shows "not measured".
Judged files are JSONL records with `id` (or `item_id`) and `label` (bool), as evaluation/judges/judge.py writes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

SEED, N_BOOT = 0, 10_000
NOT_MEASURED = "not measured"

MODES = [("fast", "fast (OPM)"), ("fast-max", "fast-max"), ("deep", "deep (OPM-R)"),
         ("fast-lex", "lexical fallback (FAST-B-lex)"), ("recall-only", "recall only (Claude Code path)"),
         ("rag", "RAG"), ("mem0", "mem0")]
COLUMNS = [("acc_lme", "LongMemEval acc"), ("acc_locomo", "LoCoMo acc"), ("acc_beam", "BEAM acc"),
           ("acc_abs", "abstention acc"), ("calls_q", "model calls / question"),
           ("calls_session", "model calls / saved session"), ("tok_in_q", "input tokens / question"),
           ("usd_q", "$ / question"), ("usd_save_1k", "$ to save / 1K history tokens"),
           ("usd_save_locomo", "$ to save all of LoCoMo"), ("lat_p50", "latency p50 (s)"),
           ("lat_p95", "latency p95 (s)"), ("storage_locomo", "storage / LoCoMo conversation")]
BENCH = {"lme": "lme", "longmemeval": "lme", "locomo": "locomo", "beam": "beam"}


# ------------------------------------------------------------------ statistics
def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean, in the units of `values`."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    step = max(1, 2_000_000 // max(len(v), 1))
    for i in range(0, n_boot, step):
        j = min(step, n_boot - i)
        means[i:i + j] = v[rng.integers(0, len(v), (j, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff(a: dict[str, bool], b: dict[str, bool]) -> dict:
    """Mean(a) - mean(b) in points over the common ids with a paired bootstrap CI."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n": 0, "diff": None, "lo": None, "hi": None}
    d = np.array([float(a[i]) - float(b[i]) for i in ids]) * 100
    lo, hi = bootstrap_ci(d)
    return {"n": len(ids), "diff": float(d.mean()), "lo": lo, "hi": hi}


def mcnemar_exact(a: dict[str, bool], b: dict[str, bool]) -> dict:
    """Exact two-sided McNemar test on the common ids: b = a right and ref wrong, c = a wrong and ref right."""
    ids = set(a) & set(b)
    n10 = sum(1 for i in ids if a[i] and not b[i])
    n01 = sum(1 for i in ids if b[i] and not a[i])
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / 2 ** n)
    return {"a_only": n10, "ref_only": n01, "p_exact": p}


# ------------------------------------------------------------------ files
def load_rows(path: str | Path, judged: str | Path | None = None) -> list[dict]:
    """Rows of a file (last row per item wins), with `label` joined from `judged` when given."""
    rows: dict[str, dict] = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows.pop(r["item_id"], None)               # the last row of an item wins, in file order
            rows[r["item_id"]] = r
    if judged:
        lab = {}
        for ln in Path(judged).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                j = json.loads(ln)
                lab[str(j.get("id", j.get("item_id")))] = bool(j["label"])
        for iid, r in rows.items():
            if iid in lab:
                r["label"] = lab[iid]
    return list(rows.values())


def export_judge(rows_path: str | Path, out: str | Path) -> int:
    """Judge-input records; a row with an error is exported with status 'error' (the judge scores it wrong)."""
    rows = load_rows(rows_path)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["item_id"], "bench": r["bench"], "qtype": r["qtype"],
                                "abstention": r["abstention"], "question": r["question"], "answer": r["gold"],
                                "prediction": r.get("prediction", ""), "status": "error" if r.get("error") else "ok"},
                               ensure_ascii=False) + "\n")
    return len(rows)


# ------------------------------------------------------------------ cells
def cell(value: str, source: str) -> dict:
    return {"value": value, "source": source}


def missing() -> dict:
    return cell(NOT_MEASURED, NOT_MEASURED)


def _is_error(r: dict) -> bool:
    return bool(r.get("error")) or r.get("status") == "error"


def _acc(rows: list[dict]) -> str | None:
    """Accuracy over ALL rows: an error row or a row without a judge label counts as wrong. Shows correct/N and the
    number of error and unjudged rows."""
    if not rows:
        return None
    n_err = sum(1 for r in rows if _is_error(r))
    n_unj = sum(1 for r in rows if not _is_error(r) and r.get("label") is None)
    lab = np.array([0.0 if _is_error(r) or r.get("label") is None else float(r["label"]) for r in rows]) * 100
    lo, hi = bootstrap_ci(lab)
    extra = (f", n_errors={n_err}" if n_err else "") + (f", unjudged={n_unj}" if n_unj else "")
    return f"{lab.mean():.1f}% (CI {lo:.1f}-{hi:.1f}, {int(lab.sum() / 100)}/{len(lab)}{extra})"


def _mean(rows: list[dict], key: str, fmt: str) -> str | None:
    v = [r[key] for r in rows if r.get(key) is not None]
    return format(float(np.mean(v)), fmt) if v else None


def tag(source: str, bench: str, rows: list[dict]) -> str:
    """Source tag of a cell: the manifest's source, the benchmark and the model the rows record."""
    models = sorted({str(r["model"]) for r in rows if r.get("model")})
    return f"{source} | {bench} | {'/'.join(models) if models else 'model n/a'}"


def entry_cells(bench: str, rows: list[dict], source: str) -> dict[str, dict]:
    """Every column one rows file can supply (only measured columns), each tagged with source, benchmark and model.
    LongMemEval accuracy is over all of its items; abstention is its own column over the abstention items. Latency
    uses only concurrency-1 rows. Write cost uses one write record per conversation (the last one)."""
    ok = [r for r in rows if not _is_error(r)]
    out: dict[str, str | None] = {}
    if bench == "lme":
        out["acc_lme"] = _acc(rows)
        out["acc_abs"] = _acc([r for r in rows if r.get("abstention")])
    else:
        out[f"acc_{bench}"] = _acc(rows)
    out["calls_q"] = _mean(ok, "n_calls", ".2f")
    out["tok_in_q"] = _mean(ok, "tokens_in", ".0f")
    out["usd_q"] = _mean(ok, "usd", ".5f")
    lat = [r["latency_s"] for r in ok if r.get("latency_s") is not None and r.get("concurrency") == 1]
    out["lat_p50"] = f"{np.percentile(lat, 50):.2f}" if lat else None
    out["lat_p95"] = f"{np.percentile(lat, 95):.2f}" if lat else None
    writes: dict[str, dict] = {}
    for r in rows:
        if r.get("write"):
            writes[r.get("conv_id") or r["item_id"]] = r["write"]          # file order: the last record wins
    w = list(writes.values())
    if w:
        n_s = sum(x["sessions"] for x in w)
        out["calls_session"] = f"{sum(x['calls'] for x in w) / n_s:.2f}" if n_s else None
        ht = sum(x["history_tokens"] for x in w)
        out["usd_save_1k"] = f"{sum(x['usd'] for x in w) / (ht / 1000):.5f}" if ht else None
        if bench == "locomo":
            out["usd_save_locomo"] = f"{sum(x['usd'] for x in w):.4f} ({len(w)} conversations)"
            st = [x["storage_bytes"] for x in w if x.get("storage_bytes")]
            out["storage_locomo"] = f"{np.mean(st) / 1e6:.2f} MB" if st else None
    t = tag(source, bench, rows)
    return {k: cell(v, t) for k, v in out.items() if v is not None}


def mode_cells(entries: list[dict]) -> dict[str, dict]:
    """Cells of one mode from its manifest entries ({rows, judged, bench, source}); per column the first entry (in
    order lme, locomo, beam) that can supply it wins. Nothing comes from another mode."""
    order = {"lme": 0, "locomo": 1, "beam": 2}
    cells: dict[str, dict] = {}
    for e in sorted(entries, key=lambda e: order[BENCH[e["bench"]]]):
        bench = BENCH[e["bench"]]
        for k, c in entry_cells(bench, load_rows(e["rows"], e.get("judged")), e["source"]).items():
            cells.setdefault(k, c)
    return {k: cells.get(k, missing()) for k, _ in COLUMNS}


def load_manifest(path: str | Path) -> dict:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    d = json.loads(text) if p.suffix == ".json" else __import__("yaml").safe_load(text)
    base = p.parent
    for e in d["files"]:
        for k in ("rows", "judged"):
            if e.get(k):
                e[k] = str((base / e[k]) if not Path(e[k]).is_absolute() else e[k])
    return d


def build_release(manifest: dict) -> dict[str, dict[str, dict]]:
    """{mode: {column: cell}} for every product mode (a mode without files is all 'not measured')."""
    known = {m for m, _ in MODES}
    by: dict[str, list[dict]] = {m: [] for m in known}
    for e in manifest["files"]:
        if e["mode"] not in known:
            raise ValueError(f"unknown mode {e['mode']!r}; modes are {sorted(known)}")
        by[e["mode"]].append(e)
    return {m: mode_cells(by[m]) for m, _ in MODES}


def merge(existing: dict | None, release: str, new_modes: dict[str, dict[str, dict]]) -> dict:
    """Merge a release's cells into the scorecard state: a newly measured cell replaces the old cell of the same release,
    mode and column; everything else (other releases, cells this run did not measure) is kept."""
    state = json.loads(json.dumps(existing)) if existing else {"releases": [], "data": {}}
    if release not in state["releases"]:
        state["releases"].append(release)
    cur = state["data"].setdefault(release, {})
    for m, _ in MODES:
        row = cur.setdefault(m, {k: missing() for k, _ in COLUMNS})
        for k, _ in COLUMNS:
            new = new_modes.get(m, {}).get(k)
            if new and new["value"] != NOT_MEASURED:
                row[k] = new
            row.setdefault(k, missing())
    return state


def _show(c: dict, release: str | None = None) -> str:
    if c["value"] == NOT_MEASURED:
        return NOT_MEASURED
    return f"{c['value']} [{c['source']}{'; ' + release if release else ''}]"


def render(state: dict) -> str:
    """Markdown: the current table (newest measured cell per mode and column, release named) then one table per release."""
    head = "| Mode | " + " | ".join(n for _, n in COLUMNS) + " |\n|" + "---|" * (len(COLUMNS) + 1) + "\n"
    out = ["# Product scorecard", "",
           "One row per product mode, same columns every release. Every cell names its source; a cell never borrows "
           "from another mode. 'not measured' means no rows were provided for that cell.", "",
           "## Current (newest measured cell per mode and column)", "", head.rstrip("\n")]
    for m, name in MODES:
        cells = []
        for k, _ in COLUMNS:
            found = next((state["data"][r][m][k] | {"rel": r} for r in reversed(state["releases"])
                          if state["data"].get(r, {}).get(m, {}).get(k, missing())["value"] != NOT_MEASURED), None)
            cells.append(_show(found, found["rel"]) if found else NOT_MEASURED)
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    for r in reversed(state["releases"]):
        out += ["", f"## Release {r}", "", head.rstrip("\n")]
        for m, name in MODES:
            row = state["data"][r].get(m, {})
            out.append(f"| {name} | " + " | ".join(_show(row.get(k, missing())) for k, _ in COLUMNS) + " |")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ CLI
def _labels(path: str) -> dict[str, bool]:
    recs = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    return {str(r.get("id", r.get("item_id"))): bool(r["label"]) for r in recs}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export-judge")
    e.add_argument("--rows", required=True)
    e.add_argument("--out", required=True)
    d = sub.add_parser("diff")
    d.add_argument("--judged", required=True)
    d.add_argument("--ref-judged", required=True)
    t = sub.add_parser("table")
    t.add_argument("--manifest", required=True, help="JSON/YAML: {files: [{rows, judged, mode, bench, source}]}")
    t.add_argument("--release", required=True)
    t.add_argument("--existing", help="scorecard JSON sidecar of earlier releases to merge into")
    t.add_argument("--out-md", required=True)
    t.add_argument("--out-json", required=True)
    a = p.parse_args(argv)
    if a.cmd == "export-judge":
        print(f"{export_judge(a.rows, a.out)} records")
    elif a.cmd == "diff":
        x, y = _labels(a.judged), _labels(a.ref_judged)
        print(json.dumps({**paired_diff(x, y), "mcnemar": mcnemar_exact(x, y)}))
    else:
        old = json.loads(Path(a.existing).read_text(encoding="utf-8")) if a.existing and Path(a.existing).exists() else None
        state = merge(old, a.release, build_release(load_manifest(a.manifest)))
        Path(a.out_json).write_text(json.dumps(state, indent=1), encoding="utf-8")
        Path(a.out_md).write_text(render(state), encoding="utf-8")


if __name__ == "__main__":
    main()
