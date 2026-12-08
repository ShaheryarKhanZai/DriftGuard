"""Selects and runs the validation script for a dataset type."""
import importlib
from typing import Any, Dict, List

DATASET_TYPES: List[Dict[str, str]] = [
    {"id": "tabular", "label": "Tabular", "accepts": "CSV, TSV, Parquet, Excel, JSON"},
    {"id": "text", "label": "Text", "accepts": "TXT, MD, JSON, JSONL, CSV"},
    {"id": "vision", "label": "Computer Vision", "accepts": "PNG, JPG, BMP, GIF, WEBP, TIFF"},
    {"id": "timeseries", "label": "Time Series", "accepts": "CSV, TSV, Parquet"},
    {"id": "audio", "label": "Audio", "accepts": "WAV, MP3, FLAC, OGG, M4A"},
]
TYPE_IDS = [t["id"] for t in DATASET_TYPES]
VALIDATOR_MODULES = {t: f"validate.validate_{t}" for t in TYPE_IDS}


_EXT_TO_TYPE = {}
for _e in (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"):
    _EXT_TO_TYPE[_e] = "vision"
for _e in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
    _EXT_TO_TYPE[_e] = "audio"
for _e in (".txt", ".md"):
    _EXT_TO_TYPE[_e] = "text"
for _e in (".parquet", ".xlsx", ".xls"):
    _EXT_TO_TYPE[_e] = "tabular"  # .csv/.json are ambiguous between types, so not used for hints
_LABELS = {t["id"]: t["label"] for t in DATASET_TYPES}


def detect_modality(dataset_dir: str):
    """Best guess of the modality from file extensions, or None if unclear/ambiguous."""
    from collections import Counter
    from pathlib import Path
    c = Counter()
    for p in Path(dataset_dir).rglob("*"):
        if p.is_file() and not p.name.startswith("."):
            t = _EXT_TO_TYPE.get(p.suffix.lower())
            if t:
                c[t] += 1
    return c.most_common(1)[0][0] if c else None


def validate_dataset(dataset_type: str, dataset_dir: str) -> Dict[str, Any]:
    """Run validate(dataset_dir) for the modality. Never raises."""
    if dataset_type not in VALIDATOR_MODULES:
        return {"success": False, "modality": dataset_type, "errors": [f"Unknown dataset type '{dataset_type}'"], "warnings": [], "summary": {}}
    try:
        mod = importlib.import_module(VALIDATOR_MODULES[dataset_type])
        result = mod.validate(str(dataset_dir))
    except Exception as e:
        return {"success": False, "modality": dataset_type, "errors": [f"Validation script crashed: {type(e).__name__}: {e}"], "warnings": [], "summary": {}}
    if not isinstance(result, dict) or "success" not in result:
        return {"success": False, "modality": dataset_type, "errors": ["Validation script returned an invalid response"], "warnings": [], "summary": {}}
    result.setdefault("errors", [])
    result.setdefault("warnings", [])
    result.setdefault("summary", {})
    if not result["success"]:
        guess = detect_modality(dataset_dir)
        if guess and guess != dataset_type:
            result["errors"].insert(0, f"These files look like {_LABELS[guess]} data, but '{_LABELS[dataset_type]}' is selected. Choose '{_LABELS[guess]}' as the dataset type.")
    return result


def check_compatibility(dataset_type: str, ref: Dict[str, Any], prod: Dict[str, Any]) -> Dict[str, Any]:
    """Cross-check two validated datasets (generic: compares `columns` when present)."""
    errors, warnings = [], []
    rc, pc = ref.get("summary", {}).get("columns"), prod.get("summary", {}).get("columns")
    if isinstance(rc, list) and isinstance(pc, list):
        shared = set(rc) & set(pc)
        if not shared:
            errors.append("Reference and production datasets share no columns")
        else:
            missing = [c for c in rc if c not in pc]
            extra = [c for c in pc if c not in rc]
            if missing:
                warnings.append(f"Columns missing in production: {', '.join(missing[:10])}")
            if extra:
                warnings.append(f"Extra columns in production: {', '.join(extra[:10])}")
    return {"compatible": not errors, "errors": errors, "warnings": warnings}
