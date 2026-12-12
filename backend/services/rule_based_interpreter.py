"""Rule-based drift interpretation (plain if/else). Used when the LLM interpreter is missing or fails.

Input : the dict built by llm_service.build_llm_input()
Output: a dict that matches schemas.LLMInterpretation

It only restates numbers that are in the input and gives generic advice. It never claims to know the real cause.
"""
from typing import Any, Dict, List

# Used only when the detector did not report a severity itself.
HIGH_SCORE = 0.5
MEDIUM_SCORE = 0.25
LOW_SCORE = 0.1

TOP_FEATURES = 5
SEVERITY_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3}

CAUSES = {
    "tabular": [
        "Change in how the data is collected or in the customer / user mix.",
        "A schema, unit, encoding or missing-value handling change upstream.",
        "Seasonal or business changes (pricing, campaigns, policy).",
    ],
    "text": [
        "Change in topic, language, writing style or source of the text.",
        "A change in cleaning, tokenizing or length limits upstream.",
        "New vocabulary (new products, events or slang).",
    ],
    "vision": [
        "Change in camera, lighting, resolution, compression or image source.",
        "New scenes, objects or backgrounds in production.",
        "A change in resizing or preprocessing.",
    ],
    "timeseries": [
        "Trend, seasonality or level shift in the underlying process.",
        "Sensor, sampling-rate or logging changes.",
        "One-off events (outages, holidays) inside the production window.",
    ],
    "audio": [
        "Change in microphone, recording room, noise level or sample rate.",
        "Different speakers, accents or content.",
        "A change in codec or preprocessing.",
    ],
}
GENERIC_CAUSES = [
    "Change in the data source or how the data is collected.",
    "A change in preprocessing upstream.",
    "A real change in the population being measured.",
]


def _num(v: Any):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _norm_sev(s: Any) -> str:
    s = str(s or "").strip().lower()
    if s == "moderate":
        return "medium"
    return s if s in SEVERITY_ORDER else ""


def _sev_from_score(score) -> str:
    if score is None:
        return ""
    if score >= HIGH_SCORE:
        return "high"
    if score >= MEDIUM_SCORE:
        return "medium"
    if score >= LOW_SCORE:
        return "low"
    return "none"


def _fmt(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".") or "0"


def _feature_line(f: Dict[str, Any]) -> str:
    parts = []
    sc = _num(f.get("score"))
    if sc is not None:
        parts.append(f"score {_fmt(sc)}")
    sev = _norm_sev(f.get("severity"))
    if sev:
        parts.append(f"severity {sev}")
    m = f.get("metrics")
    if isinstance(m, dict):
        for key in ("psi", "ks_statistic", "p_value"):
            val = _num(m.get(key))
            if val is not None:
                parts.append(f"{key} {_fmt(val)}")
    return f"{f.get('name', 'unnamed feature')}: " + (", ".join(parts) if parts else "flagged as drifted")


def rule_based_interpretation(llm_input: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
    data = llm_input if isinstance(llm_input, dict) else {}
    overall = data.get("overall") if isinstance(data.get("overall"), dict) else {}
    features = [f for f in (data.get("features") or []) if isinstance(f, dict)]
    warnings = [str(w) for w in (data.get("warnings") or [])]
    dtype = str(data.get("dataset_type") or "")
    total = data.get("total_features")
    total = total if isinstance(total, int) and total > 0 else len(features)
    truncated = bool(data.get("features_truncated"))

    flagged = sorted((f for f in features if f.get("drift_detected")), key=lambda f: -(_num(f.get("score")) or 0.0))
    score = _num(overall.get("score"))

    # ---- verdict: trust the detector first, then fall back to the numbers
    if isinstance(overall.get("drift_detected"), bool):
        detected = overall["drift_detected"]
    else:
        detected = bool(flagged) or (score is not None and score >= LOW_SCORE)

    severity = _norm_sev(overall.get("severity")) or _sev_from_score(score)
    if not severity:
        top = max((SEVERITY_ORDER.get(_norm_sev(f.get("severity")), 0) for f in flagged), default=0)
        severity = {v: k for k, v in SEVERITY_ORDER.items()}[top] if flagged else "none"
    if not detected:
        severity = "none" if severity in ("", "low", "none") else severity   # keep detector severity if it says so
    elif severity == "none":
        severity = "low"

    # ---- confidence
    if overall.get("severity") is None and score is None:
        confidence = "low"
    elif warnings or truncated or total < 5:
        confidence = "medium" if (overall.get("severity") is not None and total >= 3) else "low"
    else:
        confidence = "high"

    n_flag = len(flagged)
    share = f"{n_flag} of {total}" if total else str(n_flag)

    # ---- conclusion
    if not detected:
        conclusion = "No significant drift was detected between the reference and production data."
    elif severity == "high":
        conclusion = f"Strong drift detected: {share} features changed. Production data differs a lot from the reference data."
    elif severity == "medium":
        conclusion = f"Moderate drift detected: {share} features changed. Production data has moved away from the reference data."
    else:
        conclusion = f"Small drift detected: {share} features changed. The change is minor."
    if score is not None:
        conclusion += f" Overall drift score: {_fmt(score)}."
    conclusion = "[Drift Guard AI] " + conclusion

    # ---- findings
    findings: List[str] = []
    if detected:
        findings.append(f"{share} features were flagged as drifted.")
        for f in flagged[:TOP_FEATURES]:
            findings.append(_feature_line(f))
        if n_flag > TOP_FEATURES:
            findings.append(f"{n_flag - TOP_FEATURES} more drifted features are listed in the report tables.")
        counts = {}
        for f in flagged:
            s = _norm_sev(f.get("severity"))
            if s:
                counts[s] = counts.get(s, 0) + 1
        if counts:
            findings.append("Drifted features by severity: " + ", ".join(f"{k} {counts[k]}" for k in ("high", "medium", "low") if k in counts) + ".")
    else:
        findings.append("No feature was flagged as drifted." if features or total else "The detector reported no drift.")
        if score is not None:
            findings.append(f"Overall drift score is {_fmt(score)}.")
    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    ms = _num(metrics.get("mean_score"))
    if ms is not None:
        findings.append(f"Mean feature drift score: {_fmt(ms)}.")

    # ---- causes (generic, never presented as facts)
    causes = list(CAUSES.get(dtype, GENERIC_CAUSES)) if detected else []

    # ---- recommendations
    recs: List[str] = []
    if not detected:
        recs += ["No action needed now.", "Keep monitoring on a regular schedule."]
    elif severity == "high":
        recs += [
            "Check the top drifted features first (listed in the findings).",
            "Check the data pipeline for recent changes before trusting model outputs.",
            "Test the model on recent labelled production data; plan retraining if performance dropped.",
            "Consider alerting the model owner.",
        ]
    elif severity == "medium":
        recs += [
            "Look at the top drifted features and compare their plots.",
            "Check recent upstream or data-source changes.",
            "Track model performance and re-run this check on the next batch.",
        ]
    else:
        recs += ["No urgent action needed.", "Watch the drifted features and re-run the check on the next batch."]

    limitations = []
    if truncated:
        limitations.append("Only part of the feature list was available to this summary.")
    limitations += [f"Detector warning: {w}" for w in warnings[:3]]

    return {
        "overall_conclusion": conclusion,
        "drift_assessment": {"drift_detected": bool(detected), "severity": severity, "confidence": confidence},
        "findings": findings,
        "possible_causes": causes,
        "recommendations": recs,
        "limitations": limitations,
        "source": "rule_based",
    }
