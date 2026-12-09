"""Numeric profile of interpreter inputs. Saved with each model (reference) and compared in monitoring."""
import math
from collections import Counter
from typing import Any, Dict, Iterable, List

import numpy as np

QUANTILES = [i / 10 for i in range(11)]


def flatten_numeric(inp: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}

    def ok(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    o = inp.get("overall", {}) or {}
    if ok(o.get("score")):
        out["overall.score"] = float(o["score"])
    for k, v in (inp.get("metrics") or {}).items():
        if ok(v):
            out[f"metrics.{k}"] = float(v)
    feats = [f for f in inp.get("features", []) if isinstance(f, dict)]
    scores = [f["score"] for f in feats if ok(f.get("score"))]
    out["features.count"] = float(len(feats))
    out["features.flagged"] = float(sum(1 for f in feats if f.get("drift_detected")))
    if scores:
        out["features.max_score"], out["features.mean_score"] = float(max(scores)), float(np.mean(scores))
    return out


def build_profile(inputs: Iterable[Dict[str, Any]], min_n: int = 20) -> Dict[str, Any]:
    cols: Dict[str, List[float]] = {}
    types, sev = Counter(), Counter()
    n = 0
    for inp in inputs:
        n += 1
        types[inp.get("dataset_type", "?")] += 1
        sev[str((inp.get("overall") or {}).get("severity", "?"))] += 1
        for k, v in flatten_numeric(inp).items():
            cols.setdefault(k, []).append(v)
    numeric = {}
    for k, v in cols.items():
        if len(v) >= min_n:
            a = np.asarray(v)
            numeric[k] = {"n": len(v), "mean": float(a.mean()), "std": float(a.std()), "edges": [float(x) for x in np.quantile(a, QUANTILES)]}
    return {"n": n, "dataset_types": dict(types), "severity": dict(sev), "numeric": numeric}


def psi(edges: List[float], values: List[float], eps: float = 1e-4) -> float:
    """Population stability index of `values` against reference decile edges (reference share is ~10% per bin)."""
    e = np.unique(np.asarray(edges))
    if len(e) < 3 or not len(values):
        return 0.0
    cuts = e[1:-1]
    ref_share = np.diff(np.concatenate([[0.0], np.asarray(QUANTILES[1:])]))[: len(cuts) + 1]
    ref_share = np.full(len(cuts) + 1, 1.0 / (len(cuts) + 1)) if len(ref_share) != len(cuts) + 1 else ref_share
    idx = np.searchsorted(cuts, np.asarray(values), side="right")
    cur = np.bincount(idx, minlength=len(cuts) + 1) / len(values)
    ref = np.clip(np.full(len(cuts) + 1, 1.0 / (len(cuts) + 1)), eps, None)
    cur = np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def tvd(ref: Dict[str, int], cur: Dict[str, int]) -> float:
    """Total variation distance between two categorical count dicts."""
    keys = set(ref) | set(cur)
    rs, cs = sum(ref.values()) or 1, sum(cur.values()) or 1
    return 0.5 * sum(abs(ref.get(k, 0) / rs - cur.get(k, 0) / cs) for k in keys)
