"""Assemble the training dataset for a CT run from curated examples and human feedback.

curated/   *.jsonl  hand-reviewed TrainingRecords (always kept; win on conflicts)
feedback/  *.json   records written by POST /api/jobs/{id}/feedback (only those with a human CORRECTION become labels)

Thumbs-up interpretations are NOT used by default: training on the model's own unreviewed output reinforces its mistakes.
`--include-approved` adds them only if they also pass the automatic consistency and grounding checks.
"""
import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .evaluate import score_one
from .monitor import iter_records
from .splits import input_hash, read_jsonl, write_jsonl


def feedback_to_records(items: Iterable[Dict[str, Any]], include_approved: bool = False) -> List[Dict[str, Any]]:
    out = []
    for r in items:
        inp = r.get("llm_input")
        if not isinstance(inp, dict):
            continue                       # collected only when COLLECT_TRAINING_DATA=true
        label, kind = r.get("corrected_interpretation"), "feedback-corrected"
        if not label and include_approved and r.get("rating") == "up" and r.get("interpretation"):
            s = score_one(inp, r["interpretation"])
            if s.get("contract_valid") and s.get("severity_match") and s.get("drift_flag_match") and s.get("feature_grounding", 1) == 1 and s.get("number_grounding", 1) == 1:
                label, kind = r["interpretation"], "feedback-approved"
        if label:
            out.append({"id": f"fb-{r.get('job_id', input_hash(inp)[:12])}", "input": inp, "output": label, "source": kind,
                        "meta": {"created_at": r.get("created_at"), "app_version": r.get("app_version")}})
    return out


def merge(curated: List[Dict[str, Any]], fb: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate by input. Curated beats feedback; among feedback the corrected label beats an approved one."""
    rank = {"curated": 0, "feedback-corrected": 1, "feedback-approved": 2}
    best: Dict[str, Dict[str, Any]] = {}
    for r in curated + fb:
        h = input_hash(r["input"])
        if h not in best or rank.get(r.get("source"), 0) < rank.get(best[h].get("source"), 0):
            best[h] = r
    return list(best.values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curated", required=True, help="dir of .jsonl files")
    ap.add_argument("--feedback", required=True, help="dir containing feedback/*.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-approved", action="store_true")
    a = ap.parse_args(argv)
    curated = []
    for f in sorted(Path(a.curated).rglob("*.jsonl")):
        for r in read_jsonl(str(f)):
            r.setdefault("source", "curated")
            curated.append(r)
    fb = feedback_to_records(iter_records(a.feedback), a.include_approved)
    merged = merge(curated, fb)
    n = write_jsonl(a.out, merged)
    print(f"curated={len(curated)} feedback_labels={len(fb)} -> {n} records written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
