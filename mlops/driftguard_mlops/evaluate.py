"""Offline model evaluation: output quality against the input it was given (no gold text needed)."""
import json
import math
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

from pydantic import ValidationError

from .contracts import CONFIDENCES, InterpreterOutput, norm_sev

NUM = re.compile(r"(?<![\w.])-?\d+\.\d+%?|(?<![\w.])-?\d+%")
BACKTICK = re.compile(r"`([^`]{1,80})`")


def _numbers(obj: Any) -> List[float]:
    out: List[float] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out += _numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _numbers(v)
    return out


def _text(items: Iterable[Any]) -> str:
    return " ".join(json.dumps(i, ensure_ascii=False) if not isinstance(i, str) else i for i in items)


def _grounded(n: float, pool: List[float], pct: bool) -> bool:
    for v in pool:
        t = v * 100 if pct else v
        if abs(n - t) <= max(0.0051 if not pct else 0.51, 0.01 * abs(t)):
            return True
    return False


def feature_refs(out: Dict[str, Any]) -> List[str]:
    refs: List[str] = []
    for item in (out.get("findings") or []):
        if isinstance(item, dict):
            for k in ("feature", "name"):
                if isinstance(item.get(k), str):
                    refs.append(item[k])
        refs += BACKTICK.findall(item if isinstance(item, str) else json.dumps(item))
    return refs


def score_one(inp: Dict[str, Any], parsed: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-example booleans/ratios. `parsed` is None when the model did not return JSON."""
    r: Dict[str, Any] = {"json_valid": parsed is not None, "contract_valid": False}
    if parsed is None:
        return r
    try:
        out = InterpreterOutput.model_validate(parsed)
    except ValidationError:
        return r
    r["contract_valid"] = True
    o = inp.get("overall", {}) or {}
    a = out.drift_assessment
    r["severity_match"] = norm_sev(a.severity) == norm_sev(o.get("severity"))
    if "drift_detected" in o:
        r["drift_flag_match"] = bool(a.drift_detected) == bool(o["drift_detected"])
    r["confidence_valid"] = a.confidence.lower() in CONFIDENCES
    names = {str(f.get("name")) for f in inp.get("features", []) if isinstance(f, dict)}
    refs = feature_refs(parsed)
    if refs:
        r["feature_grounding"] = sum(1 for x in refs if x in names or x in (inp.get("metrics") or {})) / len(refs)
    claims = NUM.findall(_text(out.findings) + " " + out.overall_conclusion)
    if claims:
        pool = _numbers(inp)
        ok = sum(1 for c in claims if _grounded(float(c.rstrip("%")), pool, c.endswith("%")))
        r["number_grounding"] = ok / len(claims)
    detected = bool(a.drift_detected)
    r["complete"] = bool(out.overall_conclusion.strip()) and (not detected or (len(out.findings) >= 1 and len(out.recommendations) >= 1))
    return r


def _mean(vals: List[float]) -> Optional[float]:
    return round(sum(vals) / len(vals), 4) if vals else None


def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def rate(key: str, only_valid: bool = False) -> Optional[float]:
        vals = [float(r[key]) for r in rows if key in r and (r.get("contract_valid") or not only_valid)]
        return _mean(vals)
    n = len(rows)
    m = {
        "n": n,
        "json_valid_rate": _mean([float(r["json_valid"]) for r in rows]),
        "contract_valid_rate": _mean([float(r["contract_valid"]) for r in rows]),
        # a response that is not contract-valid counts as a failure for the quality metrics
        "severity_match_rate": _mean([float(r.get("severity_match", False)) for r in rows]),
        "drift_flag_match_rate": _mean([float(r.get("drift_flag_match", False)) for r in rows]),
        "completeness_rate": _mean([float(r.get("complete", False)) for r in rows]),
        "grounded_feature_rate": rate("feature_grounding", True),
        "numeric_grounding_rate": rate("number_grounding", True),
    }
    # no claims made -> nothing ungrounded
    for k in ("grounded_feature_rate", "numeric_grounding_rate"):
        if m[k] is None:
            m[k] = 1.0
    return m


def evaluate(records: List[Dict[str, Any]], predictions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """records: [{id, input, ...}]; predictions: {id: {parsed, latency_s?}}."""
    rows, by_type, lat = [], defaultdict(list), []
    for rec in records:
        p = predictions.get(str(rec["id"])) or {}
        row = score_one(rec["input"], p.get("parsed"))
        rows.append(row)
        by_type[rec["input"].get("dataset_type", "?")].append(row)
        if isinstance(p.get("latency_s"), (int, float)):
            lat.append(float(p["latency_s"]))
    out = _agg(rows)
    out["by_dataset_type"] = {t: _agg(v) for t, v in sorted(by_type.items())}
    if lat:
        lat.sort()
        out["latency_p95_s"] = round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 3)
    return out


def run_golden(golden: List[Dict[str, Any]], predictions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Hand-written regression cases that must always pass."""
    fails = []
    for g in golden:
        p = (predictions.get(str(g["id"])) or {}).get("parsed")
        why = []
        if p is None:
            why.append("no valid JSON")
        else:
            try:
                out = InterpreterOutput.model_validate(p)
            except ValidationError:
                out, why = None, why + ["contract violation"]
            if out is not None:
                e = g.get("expect", {})
                if "severity" in e and norm_sev(out.drift_assessment.severity) != norm_sev(e["severity"]):
                    why.append(f"severity {out.drift_assessment.severity} != {e['severity']}")
                if "drift_detected" in e and out.drift_assessment.drift_detected != e["drift_detected"]:
                    why.append("drift_detected flag wrong")
                blob = json.dumps(p, ensure_ascii=False).lower()
                why += [f"missing mention of '{m}'" for m in e.get("must_mention", []) if m.lower() not in blob]
                why += [f"forbidden mention of '{m}'" for m in e.get("forbid_mention", []) if m.lower() in blob]
        if why:
            fails.append({"id": g["id"], "reasons": why})
    return {"total": len(golden), "passed": len(golden) - len(fails), "failures": fails, "all_passed": not fails}
