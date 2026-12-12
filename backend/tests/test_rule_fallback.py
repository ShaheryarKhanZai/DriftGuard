"""Rule-based fallback when the LLM interpreter is missing, fails or returns junk."""
from config import Settings
from schemas.schemas import LLMInterpretation
from services import llm_service
from services.rule_based_interpreter import rule_based_interpretation
from tests.test_integration import _fake

DRIFTED = {
    "dataset_type": "tabular",
    "overall": {"drift_detected": True, "severity": "high", "score": 0.62},
    "metrics": {"mean_score": 0.4},
    "features": [
        {"name": "age", "drift_detected": True, "severity": "high", "score": 0.7, "metrics": {"psi": 0.7}},
        {"name": "income", "drift_detected": False, "severity": "low", "score": 0.05},
    ],
    "total_features": 2, "warnings": [],
}
CLEAN = {"dataset_type": "text", "overall": {"drift_detected": False, "severity": "low", "score": 0.03}, "features": [], "total_features": 0}


def _on(monkeypatch):
    monkeypatch.setenv("RULE_BASED_FALLBACK", "true")
    return Settings()


def test_rules_match_schema_and_detector():
    r = LLMInterpretation.model_validate(rule_based_interpretation(DRIFTED))
    assert r.drift_assessment.drift_detected and r.drift_assessment.severity == "high"
    assert any("age" in str(f) for f in r.findings)


def test_rules_no_drift():
    r = rule_based_interpretation(CLEAN)
    assert r["drift_assessment"]["drift_detected"] is False and r["possible_causes"] == []


def test_rules_survive_empty_input():
    LLMInterpretation.model_validate(rule_based_interpretation({}))
    LLMInterpretation.model_validate(rule_based_interpretation(None))


def test_unavailable_llm_falls_back(monkeypatch):
    r = llm_service.run_llm(DRIFTED, _on(monkeypatch))
    assert r["status"] == "ok" and r["source"] == "rule_based" and r["llm_status"] == "unavailable"


def test_crashing_llm_falls_back(monkeypatch):
    s = _on(monkeypatch)
    def boom(d): raise RuntimeError("out of memory")
    _fake(monkeypatch, "models.llms.drift_interpreter", interpret_drift=boom)
    r = llm_service.run_llm(DRIFTED, s)
    assert r["source"] == "rule_based" and r["llm_status"] == "failed" and "out of memory" in r["message"]


def test_invalid_llm_answer_falls_back(monkeypatch):
    s = _on(monkeypatch)
    _fake(monkeypatch, "models.llms.drift_interpreter", interpret_drift=lambda d: {"hello": 1})
    assert llm_service.run_llm(DRIFTED, s)["llm_status"] == "invalid_response"


def test_good_llm_answer_is_not_replaced(monkeypatch):
    s = _on(monkeypatch)
    good = {"overall_conclusion": "c", "drift_assessment": {"drift_detected": True, "severity": "high", "confidence": "high"},
            "findings": [], "possible_causes": [], "recommendations": [], "limitations": []}
    _fake(monkeypatch, "models.llms.drift_interpreter", interpret_drift=lambda d: good)
    assert "source" not in llm_service.run_llm(DRIFTED, s)


def test_fallback_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("RULE_BASED_FALLBACK", "false")
    assert llm_service.run_llm(DRIFTED, Settings())["status"] == "unavailable"
