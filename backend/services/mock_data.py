"""Mock drift/LLM output for UI development ONLY (ENABLE_MOCK_RESULTS=true)."""
import math
import random

FEATURES = {
    "tabular": ["age", "income", "tenure_months", "balance"],
    "text": ["doc_length", "vocab_overlap", "sentiment_score"],
    "vision": ["brightness", "contrast", "sharpness"],
    "timeseries": ["value", "trend", "seasonality"],
    "audio": ["rms_energy", "spectral_centroid", "zero_crossing_rate"],
}


def mock_drift(dataset_type: str) -> dict:
    rng = random.Random(42)
    names = FEATURES.get(dataset_type, FEATURES["tabular"])
    features, dists = [], []
    for i, n in enumerate(names):
        score = round(0.08 + 0.22 * i + rng.random() * 0.05, 3)
        sev = "high" if score > 0.5 else "medium" if score > 0.25 else "low"
        features.append({"name": n, "drift_detected": score > 0.2, "severity": sev, "score": score,
                         "metrics": {"psi": score, "ks_statistic": round(score * 0.8, 3), "p_value": round(max(0.0001, 0.5 - score), 4)}})
        shift = i * 0.6
        labels = [f"b{j}" for j in range(10)]
        ref = [round(math.exp(-((j - 4.5) ** 2) / 6), 3) for j in range(10)]
        prod = [round(math.exp(-((j - 4.5 - shift) ** 2) / 6), 3) for j in range(10)]
        dists.append({"feature": n, "kind": "histogram", "labels": labels, "reference": ref, "production": prod})
    x = list(range(60))
    return {
        "overall": {"drift_detected": True, "severity": "medium", "score": 0.31},
        "metrics": {"drifted_features": sum(f["drift_detected"] for f in features), "total_features": len(features), "mean_score": round(sum(f["score"] for f in features) / len(features), 3)},
        "features": features,
        "distributions": dists,
        "timeseries": [{"name": "rolling_mean", "x": x, "series": {"reference": [round(math.sin(i / 6), 3) for i in x], "production": [round(math.sin(i / 6) + i / 80, 3) for i in x]}}],
        "charts": [{"title": "Drift score by feature", "type": "bar", "x": names, "series": {"score": [f["score"] for f in features]}}],
        "plots": [],
        "warnings": ["MOCK DATA: generated for UI development. Not a real analysis."],
        "metadata": {"mock": True},
    }


def mock_llm() -> dict:
    return {
        "overall_conclusion": "[MOCK] Moderate distribution drift detected in several features.",
        "drift_assessment": {"drift_detected": True, "severity": "medium", "confidence": "low"},
        "findings": ["[MOCK] Later features show larger drift scores."],
        "possible_causes": ["[MOCK] Example cause for UI testing."],
        "recommendations": ["[MOCK] Example recommendation for UI testing."],
        "limitations": ["This is mock output and not a real interpretation."],
    }
