"""Integration-interface tests using fake drift/LLM modules."""
import sys
import types

import pytest

from config import Settings
from services import drift_service, llm_service
from services.drift_service import IntegrationError, normalize_result, publish_plots, run_drift


def _fake(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)


def test_drift_missing_script(monkeypatch):
    monkeypatch.setitem(drift_service.DRIFT_MODULES, "audio", "models.drift_models.audio_drift_nope")
    with pytest.raises(IntegrationError) as e:
        run_drift("audio", "a", "b", Settings())
    assert e.value.code == "drift_script_missing"


def test_drift_ok_and_normalized(monkeypatch):
    _fake(monkeypatch, "models.drift_models.text_drift", detect_drift=lambda r, p: {"overall": {"severity": "low"}, "features": [{"name": "x"}]})
    out = run_drift("text", "r", "p", Settings())
    assert out["overall"]["severity"] == "low" and out["distributions"] == [] and out["metrics"] == {}


def test_drift_invalid_returns(monkeypatch):
    _fake(monkeypatch, "models.drift_models.text_drift", detect_drift=lambda r, p: [1, 2])
    with pytest.raises(IntegrationError) as e:
        run_drift("text", "r", "p", Settings())
    assert e.value.code == "drift_invalid_response"
    _fake(monkeypatch, "models.drift_models.text_drift", detect_drift=lambda r, p: {"x": object()})
    with pytest.raises(IntegrationError):
        run_drift("text", "r", "p", Settings())


def test_drift_raises(monkeypatch):
    def boom(r, p):
        raise RuntimeError("bad")
    _fake(monkeypatch, "models.drift_models.text_drift", detect_drift=boom)
    with pytest.raises(IntegrationError) as e:
        run_drift("text", "r", "p", Settings())
    assert e.value.code == "drift_script_failed"


def test_normalize_bad_field_types():
    out = normalize_result({"features": "oops", "overall": None, "severity": "high"})
    assert out["features"] == [] and out["overall"] == {"severity": "high"} and out["warnings"]


def test_publish_plots(tmp_path):
    img = tmp_path / "p.png"
    img.write_bytes(b"png")
    s = Settings()
    s.generated_dir = tmp_path / "gen"
    out = publish_plots([{"title": "t", "path": str(img)}, {"title": "missing", "path": "/nope.png"}], "job1", s)
    assert out[0]["url"].startswith("/generated/job1/") and "error" in out[1]


GOOD = {"overall_conclusion": "c", "drift_assessment": {"drift_detected": True, "severity": "high", "confidence": "high"},
        "findings": [], "possible_causes": [], "recommendations": [], "limitations": []}


def test_llm_missing_is_unavailable():
    r = llm_service.run_llm({}, Settings())
    assert r["status"] == "unavailable" and r["interpretation"] is None


def test_llm_ok_and_invalid(monkeypatch):
    _fake(monkeypatch, "models.llms.drift_interpreter", interpret_drift=lambda d: GOOD)
    assert llm_service.run_llm({}, Settings())["status"] == "ok"
    _fake(monkeypatch, "models.llms.drift_interpreter", interpret_drift=lambda d: {"hello": 1})
    r = llm_service.run_llm({}, Settings())
    assert r["status"] == "invalid_response" and r["interpretation"] is None


def test_llm_input_has_numbers_only():
    drift = {"overall": {"severity": "low"}, "metrics": {"m": 1}, "features": [{"name": f"f{i}"} for i in range(60)],
             "distributions": [{"big": [1] * 1000}], "timeseries": [{"x": [1]}], "plots": [{"url": "/x.png"}], "warnings": []}
    val = {"reference": {"summary": {"rows": 10, "columns": ["a"], "dtypes": {"a": "int"}}}, "production": {"summary": {}}}
    out = llm_service.build_llm_input("tabular", val, drift, Settings())
    assert "distributions" not in out and "plots" not in out and "timeseries" not in out
    assert len(out["features"]) == 50 and out["features_truncated"] is True and out["total_features"] == 60


def test_drift_value_error_is_user_message(monkeypatch):
    def bad(r, p):
        raise ValueError("Reference has only 3 rows")
    _fake(monkeypatch, "models.drift_models.text_drift", detect_drift=bad)
    with pytest.raises(IntegrationError) as e:
        run_drift("text", "r", "p", Settings())
    assert e.value.code == "drift_invalid_input" and e.value.message == "Reference has only 3 rows"


def test_llm_input_strips_long_definitions():
    drift = {"overall": {"score": 0.5, "score_definition": "x" * 500}, "metrics": {"a": 1, "b": None},
             "features": [{"name": "f", "score_definition": "y" * 300, "score": 0.1}], "warnings": [], "metadata": {}}
    out = llm_service.build_llm_input("tabular", {"reference": {}, "production": {}}, drift, Settings())
    assert "score_definition" not in out["overall"] and "score_definition" not in out["features"][0]
    assert out["metrics"] == {"a": 1}
