"""Batch prediction for evaluation. `baseline` needs nothing; `hf` loads base model + LoRA adapter (GPU recommended)."""
import json
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List

from . import baseline
from .prompting import extract_json


def predict_baseline(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in records:
        t0 = time.time()
        parsed = baseline.interpret(r["input"])
        out.append({"id": str(r["id"]), "raw": json.dumps(parsed), "parsed": parsed, "latency_s": round(time.time() - t0, 4)})
    return out


def unpack_model(model_path: str) -> str:
    """SageMaker hands processing steps a model.tar.gz. Extract it next to itself."""
    p = Path(model_path)
    tar = p / "model.tar.gz" if p.is_dir() else p
    if tar.is_file() and tar.name.endswith(".tar.gz"):
        dest = tar.parent / "model_unpacked"
        dest.mkdir(exist_ok=True)
        with tarfile.open(tar) as t:
            t.extractall(dest, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(dest)
        return str(dest)
    return str(p)


def load_hf(model_dir: str):
    """(model, tokenizer) with the same prompt settings as training. See runtime.py."""
    from .runtime import load
    return load(model_dir)


def generate_one(model, tok, inp: Dict[str, Any], max_new_tokens: int = None) -> str:
    from .runtime import generate
    return generate(model, tok, inp, max_new_tokens)


def predict_hf(records: List[Dict[str, Any]], model_dir: str) -> List[Dict[str, Any]]:
    model, tok = load_hf(unpack_model(model_dir))
    res = []
    for r in records:
        t0 = time.time()
        raw = generate_one(model, tok, r["input"])
        res.append({"id": str(r["id"]), "raw": raw, "parsed": extract_json(raw), "latency_s": round(time.time() - t0, 3)})
    return res
