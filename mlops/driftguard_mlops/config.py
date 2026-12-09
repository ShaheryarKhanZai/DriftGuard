"""Pipeline configuration (config/pipeline.yaml). Versioned in git, so every run is reproducible."""
import copy
import os
from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "pipeline.yaml"


def _merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str = None, overrides: Dict[str, Any] = None) -> Dict[str, Any]:
    p = Path(path or os.getenv("PIPELINE_CONFIG") or DEFAULT_PATH)
    with open(p) as f:
        cfg = yaml.safe_load(f) or {}
    return _merge(cfg, overrides or {})
