"""Data validation gate for the training dataset (runs before every training job)."""
import re
from collections import Counter
from typing import Any, Dict, Iterable, List

from pydantic import ValidationError

from .contracts import DATASET_TYPES, TrainingRecord, norm_sev
from .profile import build_profile
from .prompting import compact
from .splits import input_hash

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def _check(name: str, passed: bool, detail: str, level: str = "error", value: Any = None) -> Dict[str, Any]:
    return {"name": name, "passed": bool(passed), "level": level, "detail": detail, "value": value}


def validate_records(records: List[Dict[str, Any]], cfg: Dict[str, Any], golden_hashes: Iterable[str] = ()) -> Dict[str, Any]:
    c = cfg["data_validation"]
    checks: List[Dict[str, Any]] = []
    valid, bad = [], []
    for i, r in enumerate(records):
        try:
            valid.append(TrainingRecord.model_validate(r))
        except ValidationError as e:
            bad.append((i, str(e).splitlines()[0][:120]))
    n = len(records)
    rate = len(valid) / n if n else 0.0
    checks.append(_check("min_records", n >= c["min_records"], f"{n} records (need >= {c['min_records']})", value=n))
    checks.append(_check("schema_valid_rate", rate >= c["min_schema_valid_rate"], f"{rate:.3f} valid" + (f"; first error at line {bad[0][0] + 1}: {bad[0][1]}" if bad else ""), value=round(rate, 4)))

    ids = Counter(r.id for r in valid)
    dup_ids = sum(1 for v in ids.values() if v > 1)
    checks.append(_check("unique_ids", dup_ids == 0, f"{dup_ids} duplicated ids", value=dup_ids))
    hashes = Counter(input_hash(r.input.model_dump()) for r in valid)
    dup_in = sum(v - 1 for v in hashes.values() if v > 1)
    dup_rate = dup_in / len(valid) if valid else 0.0
    checks.append(_check("duplicate_inputs", dup_rate <= c["max_duplicate_input_rate"], f"{dup_rate:.3f} duplicate inputs", value=round(dup_rate, 4)))

    # label consistency: the interpreter must not contradict the numbers it was given
    mism = sum(1 for r in valid if norm_sev(r.output.drift_assessment.severity) != norm_sev(r.input.overall.get("severity")))
    mrate = mism / len(valid) if valid else 0.0
    checks.append(_check("label_consistency", mrate <= c["max_label_mismatch_rate"], f"{mrate:.3f} of labels disagree with input severity", value=round(mrate, 4)))

    sev = Counter(norm_sev(r.output.drift_assessment.severity) for r in valid)
    checks.append(_check("severity_classes", len(sev) >= c["min_severity_classes"], f"classes present: {dict(sev)}", value=len(sev)))
    if valid:
        share = min(sev.values()) / len(valid)
        checks.append(_check("class_balance", share >= c["min_class_share"], f"smallest class share {share:.3f}", level="warn", value=round(share, 4)))

    types = Counter(r.input.dataset_type for r in valid)
    unknown = [t for t in types if t not in DATASET_TYPES]
    checks.append(_check("known_dataset_types", not unknown, f"unknown types: {unknown}", value=unknown))
    thin = [t for t in DATASET_TYPES if types.get(t, 0) < c["min_per_dataset_type"]]
    checks.append(_check("modality_coverage", not thin, f"types below {c['min_per_dataset_type']} examples: {thin}", level="warn", value=thin))

    pii = sum(1 for r in valid if EMAIL.search(compact(r.input.model_dump()) + compact(r.output.model_dump())))
    checks.append(_check("no_pii_patterns", pii == 0, f"{pii} records contain email-like strings", value=pii))
    too_long = sum(1 for r in valid if len(compact(r.input.model_dump())) > c["max_input_chars"])
    checks.append(_check("input_size", too_long == 0, f"{too_long} inputs longer than {c['max_input_chars']} chars", level="warn", value=too_long))
    gh = set(golden_hashes)
    leak = sum(1 for r in valid if input_hash(r.input.model_dump()) in gh)
    checks.append(_check("golden_leakage", leak == 0, f"{leak} training inputs equal golden-set inputs (they will be excluded)", level="warn", value=leak))

    passed = all(ch["passed"] for ch in checks if ch["level"] == "error")
    return {"passed": passed, "n_records": n, "n_valid": len(valid), "checks": checks,
            "failed": [ch["name"] for ch in checks if not ch["passed"] and ch["level"] == "error"],
            "warnings": [ch["name"] for ch in checks if not ch["passed"] and ch["level"] == "warn"],
            "profile": build_profile([r.input.model_dump() for r in valid])}
