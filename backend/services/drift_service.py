"""Selects and calls the drift detection script for a dataset type."""
import importlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict

from config import Settings
from services.validation_service import TYPE_IDS

DRIFT_MODULES = {t: f"models.drift_models.{t}_drift" for t in TYPE_IDS}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif"}


class IntegrationError(Exception):
    def __init__(self, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


def _expected_path(modname: str) -> str:
    return "backend/" + modname.replace(".", "/") + ".py"


def import_script(modname: str, label: str):
    """Import an integration module with precise errors. Raises IntegrationError."""
    try:
        return importlib.import_module(modname)
    except ModuleNotFoundError as e:
        if e.name == modname:
            raise IntegrationError(f"{label}_script_missing", f"{label.capitalize()} script not found. Expected file: {_expected_path(modname)}")
        raise IntegrationError(f"{label}_script_import_failed", f"{modname} failed to import because module '{e.name}' is missing. Install it in the backend environment.")
    except Exception as e:
        raise IntegrationError(f"{label}_script_import_failed", f"{modname} failed to import: {type(e).__name__}: {e}")


def _as_list(value, name, warnings):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    warnings.append(f"Drift result field '{name}' should be a list and was ignored")
    return []


def normalize_result(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Fill defaults; keep unknown fields. See docs/INTEGRATION_GUIDE.md."""
    out = dict(raw)
    warnings = [str(w) for w in raw.get("warnings", [])] if isinstance(raw.get("warnings"), list) else []
    overall = raw.get("overall")
    if not isinstance(overall, dict):
        overall = {k: raw[k] for k in ("drift_detected", "severity", "score") if k in raw}
    out["overall"] = overall
    out["metrics"] = raw["metrics"] if isinstance(raw.get("metrics"), dict) else {}
    for key in ("features", "distributions", "timeseries", "charts", "plots"):
        out[key] = _as_list(raw.get(key), key, warnings)
    out["metadata"] = raw["metadata"] if isinstance(raw.get("metadata"), dict) else {}
    out["warnings"] = warnings
    return out


def publish_plots(plots: list, job_id: str, settings: Settings) -> list:
    """Copy plot image files into generated/<job_id>/ and attach a public URL."""
    published, out_dir = [], settings.generated_dir / job_id
    for i, p in enumerate(plots):
        if not isinstance(p, dict):
            continue
        item = {k: v for k, v in p.items() if k not in ("path",)}
        uri = p.get("data_uri")
        if isinstance(uri, str) and uri.startswith("data:image/"):
            published.append(item)
            continue
        path = p.get("path")
        if not path:
            continue
        src = Path(str(path))
        if not src.is_file() or src.suffix.lower() not in IMAGE_EXT:
            item["error"] = "Plot file not found or unsupported type"
            published.append(item)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        name = f"{i}_{uuid.uuid4().hex[:6]}{src.suffix.lower()}"
        shutil.copyfile(src, out_dir / name)
        item["url"] = f"/generated/{job_id}/{name}"
        published.append(item)
    return published


def run_drift(dataset_type: str, reference_path: str, production_path: str, settings: Settings) -> Dict[str, Any]:
    modname = DRIFT_MODULES.get(dataset_type)
    if modname is None:
        raise IntegrationError("unknown_dataset_type", f"Unknown dataset type '{dataset_type}'")
    try:
        mod = import_script(modname, "drift")
    except IntegrationError as e:
        if e.code == "drift_script_missing" and settings.enable_mock_results:
            from services.mock_data import mock_drift
            return normalize_result(mock_drift(dataset_type))
        raise
    fn = getattr(mod, "detect_drift", None)
    if not callable(fn):
        raise IntegrationError("drift_script_invalid", f"{_expected_path(modname)} must define detect_drift(reference_path, production_path)")
    try:
        result = fn(reference_path, production_path)
    except ValueError as e:  # drift scripts raise ValueError with a user-safe message for bad input
        raise IntegrationError("drift_invalid_input", str(e))
    except Exception as e:
        raise IntegrationError("drift_script_failed", f"detect_drift raised {type(e).__name__}: {e}")
    if not isinstance(result, dict):
        raise IntegrationError("drift_invalid_response", "detect_drift must return a dict")
    try:
        json.dumps(result)
    except (TypeError, ValueError) as e:
        raise IntegrationError("drift_invalid_response", f"detect_drift result is not JSON-serializable: {e}")
    return normalize_result(result)
