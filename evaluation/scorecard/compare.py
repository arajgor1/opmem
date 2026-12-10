"""Paired comparison of two label files (as written by evaluation/judges/judge.py).

  python -m evaluation.scorecard.compare A.labels.primary.jsonl B.labels.primary.jsonl

Prints one JSON object over the ids both files hold: n, the accuracy of A and of B (percent), the paired difference A - B
in points with a 95% percentile bootstrap interval (10,000 resamples of the paired differences, numpy seed 0) and the exact
two-sided McNemar test (`a_only`: A right and B wrong; `b_only`: the reverse; `p_exact`). Records with a `label` are
compared as right/wrong; records without one (BEAM) are compared on their `score` and get no McNemar test.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

N_BOOT, SEED = 10_000, 0


def load_values(path: str | Path) -> dict[str, float]:
    """{id: 1.0/0.0 for a boolean label, else the record's score}; the last record of an id wins."""
    out: dict[str, float] = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            v = r.get("label")
            out[str(r.get("id", r.get("item_id")))] = float(bool(v)) if v is not None else float(r["score"])
    return out


def is_binary(a: dict[str, float], b: dict[str, float]) -> bool:
    return all(v in (0.0, 1.0) for v in [*a.values(), *b.values()])


def bootstrap_ci(d: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean of `d`."""
    rng = np.random.default_rng(seed)
    n = len(d)
    means = np.empty(n_boot)
    step = max(1, 2_000_000 // max(n, 1))
    for i in range(0, n_boot, step):
        j = min(step, n_boot - i)
        means[i:i + j] = d[rng.integers(0, n, (j, n))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(a: dict[str, float], b: dict[str, float]) -> dict:
    """Exact two-sided McNemar test on the common ids."""
    ids = set(a) & set(b)
    n10 = sum(1 for i in ids if a[i] and not b[i])
    n01 = sum(1 for i in ids if b[i] and not a[i])
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / 2 ** n)
    return {"a_only": n10, "b_only": n01, "p_exact": p}


def compare(a: dict[str, float], b: dict[str, float]) -> dict:
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n": 0}
    x, y = np.array([a[i] for i in ids]) * 100, np.array([b[i] for i in ids]) * 100
    lo, hi = bootstrap_ci(x - y)
    res = {"n": len(ids), "a": float(x.mean()), "b": float(y.mean()), "diff": float((x - y).mean()), "lo": lo, "hi": hi,
           "only_in_a": len(set(a) - set(b)), "only_in_b": len(set(b) - set(a))}
    if is_binary(a, b):
        res["mcnemar"] = mcnemar_exact(a, b)
    return res


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="label file of system A")
    p.add_argument("b", help="label file of system B (the reference)")
    ns = p.parse_args(argv)
    res = compare(load_values(ns.a), load_values(ns.b))
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
