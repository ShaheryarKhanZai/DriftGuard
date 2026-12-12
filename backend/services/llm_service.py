"""Builds the LLM input and calls the drift interpreter. Never fabricates output."""
import json
from typing import Any, Dict

from pydantic import ValidationError

from config import Settings
from schemas.schemas import LLMInterpretation
from services.drift_service import IntegrationError, import_script

LLM_MODULE = "models.llms.drift_interpreter"


def _scalarize(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only compact values (numbers, strings, short lists, small dicts)."""
    out = {}
    for k, v in (summary or {}).items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, list) and len(v) <= 20 and all(isinstance(x, (int, float, str, bool)) for x in v):
            out[k] = v
        elif isinstance(v, dict) and len(v) <= 20:
            out[k] = v
    return out


LONG_TEXT_KEYS = {"score_definition"}


def _strip_long(obj, max_len=200):
    """Remove prose-heavy fields (definitions) and very long strings; keep numbers."""
    if isinstance(obj, dict):
        return {k: _strip_long(v, max_len) for k, v in obj.items() if k not in LONG_TEXT_KEYS}
    if isinstance(obj, list):
        return [_strip_long(v, max_len) for v in obj]
    if isinstance(obj, str) and len(obj) > max_len:
        return obj[:max_len] + "..."
    return obj


def build_llm_input(dataset_type: str, validation: Dict[str, Any], drift: Dict[str, Any], settings: Settings) -> Dict[str, Any]:
    """Numbers + metadata only. No plots, images, raw distributions or time-series arrays."""
    features = drift.get("features", [])
    truncated = len(features) > settings.max_llm_features
    return {
        "dataset_type": dataset_type,
        "datasets": {
            "reference": _scalarize(validation.get("reference", {}).get("summary", {})),
            "production": _scalarize(validation.get("production", {}).get("summary", {})),
        },
        "overall": _strip_long(drift.get("overall", {})),
        "metrics": {k: v for k, v in drift.get("metrics", {}).items() if v is not None},
        "features": _strip_long(features[: settings.max_llm_features]),
        "features_truncated": truncated,
        "total_features": len(features),
        "warnings": drift.get("warnings", []),
        "metadata": _strip_long(drift.get("metadata", {})),
    }

def llm_available() -> bool:
    """Whether a remote interpreter or complete local adapter is configured."""
    try:
        mod = import_script(LLM_MODULE, "llm")
    except IntegrationError:
        return False

    # Test stubs can provide interpret_drift without the real model helpers.
    remote_check = getattr(mod, "remote_configured", None)
    adapter_dir_fn = getattr(mod, "adapter_dir", None)
    if not callable(remote_check) or not callable(adapter_dir_fn):
        return callable(getattr(mod, "interpret_drift", None))

    if remote_check():
        return True

    folder = adapter_dir_fn()
    has_weights = any(
        (folder / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    )
    has_config = any(
        (folder / name).is_file()
        for name in ("driftguard_contract.json", "model_config.json")
    )
    return has_weights and has_config
def run_llm(llm_input: Dict[str, Any], settings: Settings) -> Dict[str, Any]:
    """Returns {status, message, interpretation}. status: ok | unavailable | invalid_response | failed.

    If the LLM does not give a valid answer and settings.rule_based_fallback is on, a rule-based interpretation is
    returned instead with status "ok", source "rule_based" and llm_status holding what went wrong with the LLM.
    """
    result = _run_llm_only(llm_input, settings)
    if result["status"] == "ok" or not getattr(settings, "rule_based_fallback", False):
        return result
    try:
        from services.rule_based_interpreter import rule_based_interpretation
        interp = LLMInterpretation.model_validate(rule_based_interpretation(llm_input, result["message"])).model_dump()
    except Exception as e:   # the fallback must never break the job
        return {**result, "message": f"{result['message']} (rule-based fallback also failed: {type(e).__name__}: {e})"}
    return {
        "status": "ok",
        "source": "rule_based",
        "llm_status": result["status"],
        "message": f"AI interpreter not used ({result['status']}): {result['message']} Showing rule-based summary instead.",
        "interpretation": interp,
    }


def _run_llm_only(llm_input: Dict[str, Any], settings: Settings) -> Dict[str, Any]:
    if not llm_available():
        if settings.enable_mock_results:
            from services.mock_data import mock_llm
            return {
                "status": "ok",
                "message": "MOCK interpretation (ENABLE_MOCK_RESULTS=true)",
                "interpretation": mock_llm(),
            }
        return {
            "status": "unavailable",
            "message": "No interpreter model is configured.",
            "interpretation": None,
        }
    try:
        mod = import_script(LLM_MODULE, "llm")
    except IntegrationError as e:
        if e.code == "llm_script_missing" and settings.enable_mock_results:
            from services.mock_data import mock_llm
            return {"status": "ok", "message": "MOCK interpretation (ENABLE_MOCK_RESULTS=true)", "interpretation": mock_llm()}
        status = "unavailable" if e.code == "llm_script_missing" else "failed"
        return {"status": status, "message": e.message, "interpretation": None}

    fn = getattr(mod, "interpret_drift", None)
    if not callable(fn):
        return {"status": "failed", "message": "backend/models/llms/drift_interpreter.py must define interpret_drift(input_data)", "interpretation": None}
    try:
        raw = fn(llm_input)
    except Exception as e:
        return {"status": "failed", "message": f"interpret_drift raised {type(e).__name__}: {e}", "interpretation": None}
    try:
        json.dumps(raw)
        parsed = LLMInterpretation.model_validate(raw)
    except (TypeError, ValueError, ValidationError) as e:
        return {"status": "invalid_response", "message": f"Interpreter returned an invalid response: {str(e)[:300]}", "interpretation": None}
    return {"status": "ok", "message": "", "interpretation": parsed.model_dump()}
