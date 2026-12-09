"""Rule-based interpreter. NOT shipped in the app. Used in CI as a deterministic stand-in model and as a floor
that a trained model must beat or match in the gates. It restates the numbers and invents nothing."""
from typing import Any, Dict, List

from .contracts import norm_sev

REC = {
    "none": ["No action needed. Keep monitoring on the usual schedule."],
    "low": ["Keep monitoring. Re-run the comparison when the next production batch arrives."],
    "medium": ["Review the flagged features with the data owner.", "Check recent changes to data sources or preprocessing."],
    "high": ["Investigate the flagged features now.", "Consider retraining or recalibrating the model on recent data."],
    "critical": ["Treat as an incident. Pause automated decisions that depend on this model until the cause is known.",
                 "Retrain or roll back after identifying the cause."],
}


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def interpret(inp: Dict[str, Any]) -> Dict[str, Any]:
    o = inp.get("overall", {}) or {}
    sev = norm_sev(o.get("severity")) or "none"
    detected = bool(o.get("drift_detected", sev not in ("none", "")))
    feats: List[Dict[str, Any]] = [f for f in inp.get("features", []) if isinstance(f, dict)]
    flagged = [f for f in feats if f.get("drift_detected")]
    ranked = sorted(flagged or feats, key=lambda f: -(_num(f.get("score")) or 0))[:3]
    findings = []
    for f in ranked:
        name, score = f.get("name"), _num(f.get("score"))
        if name is None:
            continue
        findings.append(f"`{name}` shows {'drift' if f.get('drift_detected') else 'a change'}" + (f" (score {score})." if score is not None else "."))
    if _num(o.get("score")) is not None:
        findings.insert(0, f"Overall drift score is {o['score']} ({sev}).")
    warnings = [str(w) for w in inp.get("warnings", [])]
    low_sample = any(k in w.lower() for w in warnings for k in ("few", "small", "low power", "underpowered"))
    limitations = ["This summary only restates the numeric results. The cause cannot be determined from these numbers alone."] + warnings[:3]
    return {
        "overall_conclusion": (f"Drift detected with {sev} severity." if detected else "No significant drift detected."),
        "drift_assessment": {"drift_detected": detected, "severity": sev, "confidence": "low" if low_sample else "medium"},
        "findings": findings,
        "possible_causes": [],
        "recommendations": list(REC.get(sev, REC["low"])) if detected else list(REC["none"]),
        "limitations": limitations,
    }
