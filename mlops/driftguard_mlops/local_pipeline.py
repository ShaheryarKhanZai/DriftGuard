"""Runs the whole CT pipeline on one machine (no AWS). CI uses it as the pipeline smoke test.

validate data -> split -> (train: baseline stand-in) -> predict -> evaluate -> gates -> register
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from .config import load_config
from .registry import LocalRegistry
from .steps import step_evaluate, step_register, step_split, step_validate

GOLDEN = str(Path(__file__).resolve().parents[1] / "golden" / "golden_cases.jsonl")


def run(data: str, workdir: str, cfg: Dict[str, Any], golden: str = GOLDEN, registry_root: Optional[str] = None,
        model_dir: Optional[str] = None) -> Dict[str, Any]:
    w = Path(workdir)
    summary: Dict[str, Any] = {"stages": {}}
    v = step_validate(data, str(w / "validation"), cfg, golden)
    summary["stages"]["validate_data"] = {"passed": v["passed"], "failed": v["failed"], "warnings": v["warnings"]}
    if not v["passed"]:
        return {**summary, "status": "failed_data_validation", "registered": None}
    s = step_split(data, str(w / "splits"), cfg, golden)
    summary["stages"]["split"] = s
    reg = LocalRegistry(registry_root or str(w / "registry"), cfg["model_package_group"])
    ev = step_evaluate(str(w / "splits" / "test.jsonl"), golden, model_dir, str(w / "evaluation"), cfg, reg.champion_metrics())
    summary["stages"]["evaluate"] = {"gate_passed": ev["gate"]["passed"], "reasons": ev["gate"]["reasons"], "n_checks": ev["gate"]["n_checks"],
                                     "severity_match_rate": ev["metrics"]["severity_match_rate"]}
    pid = step_register(reg, model_dir or "baseline-rules", str(w / "evaluation" / "evaluation.json"), cfg["training"], {"source": "local-pipeline"})
    return {**summary, "status": "registered" if pid else "failed_model_validation", "registered": pid}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workdir", default="work/local")
    ap.add_argument("--config")
    ap.add_argument("--model-dir")
    a = ap.parse_args(argv)
    res = run(a.data, a.workdir, load_config(a.config), model_dir=a.model_dir)
    print(json.dumps(res, indent=2))
    return 0 if res["registered"] else 1


if __name__ == "__main__":
    sys.exit(main())
