"""Batch prediction for evaluation. `baseline` needs nothing; `hf` loads base model + LoRA adapter (GPU recommended)."""
import json
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List

from . import baseline
from .prompting import build_messages, extract_json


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
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mc = json.loads((Path(model_dir) / "model_config.json").read_text())
    base = mc["base_model_id"]
    tok = AutoTokenizer.from_pretrained(model_dir if (Path(model_dir) / "tokenizer_config.json").exists() else base)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, device_map="auto" if torch.cuda.is_available() else None)
    model = PeftModel.from_pretrained(model, model_dir)
    model.eval()
    return model, tok


def generate_one(model, tok, inp: Dict[str, Any], max_new_tokens: int = 900) -> str:
    import torch
    text = tok.apply_chat_template(build_messages(inp), tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def predict_hf(records: List[Dict[str, Any]], model_dir: str) -> List[Dict[str, Any]]:
    model, tok = load_hf(unpack_model(model_dir))
    res = []
    for r in records:
        t0 = time.time()
        raw = generate_one(model, tok, r["input"])
        res.append({"id": str(r["id"]), "raw": raw, "parsed": extract_json(raw), "latency_s": round(time.time() - t0, 3)})
    return res
