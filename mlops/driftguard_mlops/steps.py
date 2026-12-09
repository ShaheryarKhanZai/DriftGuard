"""Pipeline steps as plain functions. Used by the CLI (and so by SageMaker steps) and by the local pipeline."""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .data_validation import validate_records
from .evaluate import evaluate, run_golden
from .gates import decide
from .predict import predict_baseline, predict_hf
from .splits import input_hash, read_jsonl, split_records, write_jsonl


def read_dataset(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"No .jsonl files under {path}")
    out: List[Dict[str, Any]] = []
    for f in files:
        out += read_jsonl(str(f))
    return out


def golden_hashes(golden: List[Dict[str, Any]]):
    return [input_hash(g["input"]) for g in golden]


def step_validate(data: str, out_dir: str, cfg: Dict[str, Any], golden_path: Optional[str] = None) -> Dict[str, Any]:
    golden = read_jsonl(golden_path) if golden_path else []
    rep = validate_records(read_dataset(data), cfg, golden_hashes(golden))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    profile = rep.pop("profile")
    (out / "validation_report.json").write_text(json.dumps(rep, indent=2))
    (out / "reference_profile.json").write_text(json.dumps(profile))
    return rep


def step_split(data: str, out_dir: str, cfg: Dict[str, Any], golden_path: Optional[str] = None) -> Dict[str, Any]:
    golden = read_jsonl(golden_path) if golden_path else []
    s = cfg["split"]
    train, val, test, dropped = split_records(read_dataset(data), s["val_frac"], s["test_frac"], s["seed"], golden_hashes(golden))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"train": write_jsonl(str(out / "train.jsonl"), train), "validation": write_jsonl(str(out / "validation.jsonl"), val),
           "test": write_jsonl(str(out / "test.jsonl"), test), "excluded_golden_overlap": dropped}
    (out / "split_report.json").write_text(json.dumps(rep, indent=2))
    return rep


def step_predict(records: List[Dict[str, Any]], model_dir: Optional[str]) -> List[Dict[str, Any]]:
    return predict_baseline(records) if not model_dir else predict_hf(records, model_dir)


def step_evaluate(test_path: str, golden_path: str, model_dir: Optional[str], out_dir: str, cfg: Dict[str, Any],
                  champion_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Predict on test + golden, compute metrics, compare with baseline and champion, decide the gate."""
    test = read_jsonl(test_path)
    golden = read_jsonl(golden_path)
    preds = {p["id"]: p for p in step_predict(test + golden, model_dir)}
    metrics = evaluate(test, preds)
    gold = run_golden(golden, preds)
    base_preds = {p["id"]: p for p in predict_baseline(test)}
    base_metrics = evaluate(test, base_preds)
    gate = decide(metrics, cfg, golden=gold, champion=champion_metrics, baseline=base_metrics if model_dir else None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {"metrics": metrics, "baseline_metrics": base_metrics, "golden": gold, "gate": gate, "champion_metrics": champion_metrics,
              "model": "baseline-rules" if not model_dir else model_dir}
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
    (out / "metrics.json").write_text(json.dumps({"metrics": metrics}, indent=2))
    write_jsonl(str(out / "predictions.jsonl"), preds.values())
    return result


def step_register(registry, artifact_uri: str, evaluation_path: str, params: Dict[str, Any], meta: Dict[str, Any], **kw) -> Optional[str]:
    ev = json.loads(Path(evaluation_path).read_text())
    if not ev["gate"]["passed"]:
        return None
    return registry.register(artifact_uri, ev["metrics"], ev["gate"], params, meta, **kw)
