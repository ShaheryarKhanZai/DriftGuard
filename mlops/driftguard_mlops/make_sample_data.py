"""Synthetic training data for smoke tests and CI ONLY. Real training data comes from curated examples
and user feedback (see docs/MLOPS.md). Never train a production model on this."""
import argparse
import random
from typing import Any, Dict, List

from . import baseline
from .contracts import DATASET_TYPES
from .splits import write_jsonl

FEATURES = {"tabular": ["age", "income", "tenure", "balance", "region"], "text": ["length", "vocab_overlap", "sentiment"],
            "vision": ["brightness", "contrast", "sharpness", "noise"], "timeseries": ["level", "trend", "seasonality", "volatility"],
            "audio": ["rms_energy", "spectral_centroid", "zero_crossing_rate", "snr"]}


def _sev(score: float) -> str:
    return "none" if score < 0.1 else "low" if score < 0.25 else "medium" if score < 0.5 else "high" if score < 0.75 else "critical"


def make_input(rng: random.Random, i: int) -> Dict[str, Any]:
    t = DATASET_TYPES[i % len(DATASET_TYPES)]
    score = round(min(0.99, max(0.0, rng.betavariate(1.2, 2.2) + (0.35 if i % 11 == 0 else 0))), 3)
    sev = _sev(score)
    feats = []
    for name in FEATURES[t]:
        s = round(max(0.0, min(1.0, score + rng.uniform(-0.2, 0.2))), 3)
        feats.append({"name": name, "drift_detected": s >= 0.2, "severity": _sev(s), "score": s, "drift_type": rng.choice(["covariate", "label", "concept"])})
    flagged = sum(f["drift_detected"] for f in feats)
    warn = ["Small sample: low power."] if rng.random() < 0.15 else []
    return {"dataset_type": t, "overall": {"drift_detected": sev != "none", "severity": sev, "score": score},
            "metrics": {"drifted_features": flagged, "total_features": len(feats), "mean_score": round(sum(f["score"] for f in feats) / len(feats), 3)},
            "features": feats, "features_truncated": False, "total_features": len(feats), "warnings": warn, "metadata": {"n_reference": rng.randint(300, 5000), "n_production": rng.randint(300, 5000)}}


def make_records(n: int, seed: int = 1) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        inp = make_input(rng, i)
        out.append({"id": f"syn-{seed}-{i:05d}", "input": inp, "output": baseline.interpret(inp), "source": "synthetic", "meta": {}})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    print(f"wrote {write_jsonl(a.out, make_records(a.n, a.seed))} synthetic records to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
