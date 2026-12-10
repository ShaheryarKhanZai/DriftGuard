"""Load the interpreter (base model + LoRA adapter) and generate one answer exactly the way it was trained.

Used by batch evaluation (predict.py) and by the SageMaker serving container, so both see the same prompt.
If the model folder holds `driftguard_contract.json` (written by the Kaggle training notebook) the system prompt, the
chat-template flags (Qwen3.5: enable_thinking=False), the stop tokens and the trained modalities come from it.
Folders written by mlops/train.py only have `model_config.json`; those use the repo prompt and default settings.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .prompting import SYSTEM_PROMPT, compact

CONTRACT_FILE = "driftguard_contract.json"
MODEL_CONFIG_FILE = "model_config.json"
MIN_NEW_TOKENS = 1200       # answers in the dataset reach ~3,000 characters; a 640-token cap cuts them off


class UnsupportedModality(ValueError):
    pass


def default_meta() -> Dict[str, Any]:
    return {"base_model": None, "revision": None, "system_prompt": SYSTEM_PROMPT, "template_kwargs": {}, "eos_ids": [],
            "modalities": None, "max_new_tokens": MIN_NEW_TOKENS, "source": "default"}


def read_meta(model_dir: str) -> Dict[str, Any]:
    d = Path(model_dir)
    if (d / CONTRACT_FILE).is_file():
        c = json.loads((d / CONTRACT_FILE).read_text(encoding="utf-8"))
        mods = [m for m in c.get("modalities") or [] if m and m != "unknown"]
        return {"base_model": c["base_model"], "revision": c.get("base_model_revision"), "system_prompt": c.get("system_prompt") or SYSTEM_PROMPT,
                "template_kwargs": c.get("chat_template_kwargs", {"enable_thinking": False}), "eos_ids": list(c.get("eos_ids") or []),
                "modalities": mods or None, "max_new_tokens": max(int(c.get("max_new_tokens") or 0), MIN_NEW_TOKENS), "source": CONTRACT_FILE}
    if (d / MODEL_CONFIG_FILE).is_file():
        c = json.loads((d / MODEL_CONFIG_FILE).read_text(encoding="utf-8"))
        return {**default_meta(), "base_model": c["base_model_id"], "source": MODEL_CONFIG_FILE}
    raise FileNotFoundError(f"No {CONTRACT_FILE} or {MODEL_CONFIG_FILE} in {model_dir}")


def check_modality(meta: Dict[str, Any], dataset_type: Optional[str]) -> None:
    """Refuse data types the model never saw in training, instead of returning a made-up interpretation."""
    mods = meta.get("modalities")
    if mods and dataset_type and dataset_type not in mods:
        raise UnsupportedModality(f"This model was trained on {', '.join(mods)} only, not '{dataset_type}'. No interpretation is given.")


def load(model_dir: str):
    """Returns (model, tokenizer). The metadata is kept on the tokenizer as `dg_meta`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    meta = read_meta(model_dir)
    cuda = torch.cuda.is_available()
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
    tok = AutoTokenizer.from_pretrained(model_dir if (Path(model_dir) / "tokenizer_config.json").exists() else meta["base_model"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def _from(cls):
        kw = dict(revision=meta["revision"], device_map="auto" if cuda else None)
        try:
            return cls.from_pretrained(meta["base_model"], dtype=dtype, **kw)          # transformers >= 5
        except TypeError:
            return cls.from_pretrained(meta["base_model"], torch_dtype=dtype, **kw)    # transformers 4.x

    try:
        model = _from(AutoModelForCausalLM)
    except Exception:                       # Qwen3.5 is a multimodal checkpoint; the training notebook has the same fallback
        from transformers import AutoModelForImageTextToText
        model = _from(AutoModelForImageTextToText)
    model = PeftModel.from_pretrained(model, str(model_dir)).merge_and_unload().eval()
    meta["eos_ids"] = sorted({int(i) for i in meta["eos_ids"]} | ({int(tok.eos_token_id)} if tok.eos_token_id is not None else set()))
    tok.dg_meta = meta
    return model, tok


def build_prompt(tok, inp: Dict[str, Any]) -> str:
    meta = getattr(tok, "dg_meta", None) or default_meta()
    msgs = [{"role": "system", "content": meta["system_prompt"]}, {"role": "user", "content": compact(inp)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **meta["template_kwargs"])


def generate(model, tok, inp: Dict[str, Any], max_new_tokens: Optional[int] = None) -> str:
    import torch
    meta = getattr(tok, "dg_meta", None) or default_meta()
    enc = tok(build_prompt(tok, inp), return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens or meta["max_new_tokens"], do_sample=False,
                             eos_token_id=meta["eos_ids"] or None, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
