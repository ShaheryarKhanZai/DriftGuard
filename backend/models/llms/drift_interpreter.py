"""Runs the fine-tuned DriftGuard interpreter LLM on the output of a drift detector.

The pipeline (services/pipeline.py -> services/llm_service.py) imports this file by name and calls

    interpret_drift(input_data: dict) -> dict

where ``input_data`` is what ``llm_service.build_llm_input()`` produces from a ``detect_drift()`` result. The returned dict
matches ``schemas.LLMInterpretation``. Any failure raises, and the app then shows the reason and no interpretation
(it never invents one).

Two ways to run the model (first match wins):

1. Remote  - INTERPRETER_ENDPOINT_NAME (SageMaker) or INTERPRETER_URL (HTTP), via models/llms/remote_client.py.
2. Local   - the LoRA adapter folder produced by the training notebook (driftguard_qwen35_finetune_kaggle.ipynb),
             by default ``backend/models/llms/adapter/``. The folder must contain adapter_model.safetensors,
             adapter_config.json, the tokenizer files and driftguard_contract.json (the notebook writes all of them).
             The base model is downloaded from the Hugging Face Hub on first use unless INTERPRETER_BASE_MODEL points to a
             local copy. Needs ``pip install -r requirements-llm.txt``.

Setup (from the backend folder):

    pip install -r requirements-llm.txt
    python -m models.llms.drift_interpreter --install-adapter adapter.zip      # validates and copies it into place
    python -m models.llms.drift_interpreter --check                            # READY / NOT READY with the reason

Command line (same input the app would build, without starting the API):

    python -m models.llms.drift_interpreter --type tabular --reference path/ref --production path/prod
    python -m models.llms.drift_interpreter --input drift_result.json --type vision
    python -m models.llms.drift_interpreter --input llm_input.json --save interpretation.json

Environment (all optional, read on every call):
  INTERPRETER_ADAPTER_DIR            adapter folder (default: models/llms/adapter next to this file)
  INTERPRETER_BASE_MODEL             override the base model id/path stored in driftguard_contract.json
  INTERPRETER_DEVICE                 auto (default) | cpu | cuda
  INTERPRETER_MAX_NEW_TOKENS         default 1200 (the dataset's answers are up to ~3,000 characters)
  INTERPRETER_MAX_PROMPT_TOKENS      default 4096; flagged features are dropped from the tail until the prompt fits
  INTERPRETER_MATCH_TRAINING_VIEW    default true. Send the model the same shape of input it was trained on (see below)
  INTERPRETER_MAX_FEATURES           default 7 (the training inputs hold at most 7 feature rows)
  INTERPRETER_ALLOW_UNTRAINED_MODALITIES  default false. Refuse data types missing from the contract's "modalities" list
  INTERPRETER_ENFORCE_CONSISTENCY    default true. Reject an answer whose severity / drift_detected differ from the detector
  INTERPRETER_ENDPOINT_NAME, INTERPRETER_URL, INTERPRETER_TIMEOUT_S   remote mode (see remote_client.py)

Why the "training view": the training inputs keep only the flagged feature rows (at most 7, highest score first, with
features_truncated=true) and omit a few metadata keys the real detectors add. Sending the full 26-56 rows would put the
model far outside what it learned and make the prompt several times longer. The verdict (``overall``, ``metrics``,
``warnings``, ``total_features``) is never changed.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger("driftguard.interpreter")

HERE = Path(__file__).resolve().parent
CONTRACT_FILE = "driftguard_contract.json"       # written next to the adapter by the training notebook
MODEL_CONFIG_FILE = "model_config.json"          # written by mlops/driftguard_mlops/train.py
REQUIRED_KEYS = ("overall_conclusion", "drift_assessment", "findings", "possible_causes", "recommendations", "limitations")

# Used only when the adapter folder has no contract. Keep identical to mlops/driftguard_mlops/prompting.SYSTEM_PROMPT
# (a test in mlops/tests enforces it).
FALLBACK_SYSTEM_PROMPT = (
    "You interpret data drift detection results. You receive JSON with numeric drift results and metadata. "
    "Reply with ONE JSON object and nothing else, with keys: overall_conclusion (string), "
    "drift_assessment {drift_detected (bool), severity (string), confidence (string)}, "
    "findings (list), possible_causes (list), recommendations (list), limitations (list). "
    "Use only numbers and feature names that appear in the input. Never invent values. "
    "Keep the severity and the drift_detected flag consistent with the input. State uncertainty in limitations."
)

# Metadata the real detectors add that the training inputs never contained.
METADATA_NOT_IN_TRAINING = ("drift_type_methods", "inference_details", "experiment_id")

_LOAD_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()                     # one generation at a time: the model is shared by all jobs
_BUNDLE: Dict[str, Any] = {}                     # {"key": (adapter_dir, base, device), "tok", "model", "meta", "device"}


# --------------------------------------------------------------------------------------------- configuration
def _env(name: str, default: str = "") -> str:
    v = os.getenv(name)
    return v.strip() if v and v.strip() else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in ("1", "true", "yes", "on")


def adapter_dir() -> Path:
    return Path(_env("INTERPRETER_ADAPTER_DIR", str(HERE / "adapter"))).expanduser()


def remote_configured() -> bool:
    return bool(_env("INTERPRETER_ENDPOINT_NAME") or _env("INTERPRETER_URL"))


# --------------------------------------------------------------------------------------------- helpers shared by both modes
def norm_sev(s: Any) -> str:
    """medium and moderate are the same level (same rule as mlops contracts.norm_sev)."""
    s = str(s or "").lower()
    return "medium" if s == "moderate" else s


def compact(obj: Any) -> str:
    """Exactly how the training user turn was serialised (mlops prompting.compact)."""
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """First balanced {...} object in the text, or None. Tolerates code fences and prose around it."""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        return obj if isinstance(obj, dict) else None
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None


def _score(f: Dict[str, Any]) -> float:
    s = f.get("score")
    return float(s) if isinstance(s, (int, float)) and not isinstance(s, bool) else 0.0


def prepare_input(input_data: Dict[str, Any], max_features: Optional[int] = None, match_training_view: Optional[bool] = None) -> Dict[str, Any]:
    """Return the dict the model will see. Never touches overall / metrics / warnings / total_features."""
    if not isinstance(input_data, dict) or not input_data:
        raise ValueError("interpret_drift needs the drift result dict built by llm_service.build_llm_input")
    if match_training_view is None:
        match_training_view = _env_bool("INTERPRETER_MATCH_TRAINING_VIEW", True)
    out = dict(input_data)
    feats = [f for f in (input_data.get("features") or []) if isinstance(f, dict)]
    out.setdefault("total_features", len(feats))
    if not match_training_view:
        return out
    limit = max_features if max_features is not None else _env_int("INTERPRETER_MAX_FEATURES", 7)
    flagged = sorted((f for f in feats if f.get("drift_detected")), key=lambda f: -_score(f))   # stable: ties keep detector order
    kept = flagged[:max(0, limit)]
    out["features"] = kept
    out["features_truncated"] = bool(input_data.get("features_truncated")) or len(kept) < len(feats)
    md = input_data.get("metadata")
    if isinstance(md, dict):
        out["metadata"] = {k: v for k, v in md.items() if k not in METADATA_NOT_IN_TRAINING}
    return out


def check_output(parsed: Any, input_data: Dict[str, Any], enforce: Optional[bool] = None) -> Dict[str, Any]:
    """Readable errors for a bad answer. The app validates the full schema again afterwards."""
    if not isinstance(parsed, dict):
        raise RuntimeError("The interpreter model did not return a JSON object.")
    missing = [k for k in REQUIRED_KEYS if k not in parsed]
    da = parsed.get("drift_assessment")
    if missing or not isinstance(da, dict) or not isinstance(parsed.get("overall_conclusion"), str):
        raise RuntimeError(f"The interpreter answer is missing required fields: {missing or ['drift_assessment/overall_conclusion']}.")
    if enforce is None:
        enforce = _env_bool("INTERPRETER_ENFORCE_CONSISTENCY", True)
    overall = input_data.get("overall") or {}
    if enforce:
        if overall.get("severity") is not None and norm_sev(da.get("severity")) != norm_sev(overall["severity"]):
            raise RuntimeError(f"The interpreter answer says severity '{da.get('severity')}' but the detector reported '{overall['severity']}'. "
                               "Answer discarded (set INTERPRETER_ENFORCE_CONSISTENCY=false to see it anyway).")
        if overall.get("drift_detected") is not None and bool(da.get("drift_detected")) != bool(overall["drift_detected"]):
            raise RuntimeError("The interpreter answer contradicts the detector's drift_detected flag. Answer discarded "
                               "(set INTERPRETER_ENFORCE_CONSISTENCY=false to see it anyway).")
    return parsed


# --------------------------------------------------------------------------------------------- local model
def _read_meta(folder: Path) -> Dict[str, Any]:
    """What the model was trained with. Notebook contract first, then the mlops train.py model_config.json."""
    contract = folder / CONTRACT_FILE
    if contract.is_file():
        c = json.loads(contract.read_text(encoding="utf-8"))
        return {"base_model": c["base_model"], "revision": c.get("base_model_revision"), "system_prompt": c.get("system_prompt") or FALLBACK_SYSTEM_PROMPT,
                "template_kwargs": c.get("chat_template_kwargs", {"enable_thinking": False}), "eos_ids": c.get("eos_ids") or [], "source": CONTRACT_FILE,
                "modalities": [m for m in c.get("modalities") or [] if m and m != "unknown"] or None}
    cfg = folder / MODEL_CONFIG_FILE
    if cfg.is_file():
        c = json.loads(cfg.read_text(encoding="utf-8"))
        return {"base_model": c["base_model_id"], "revision": None, "system_prompt": FALLBACK_SYSTEM_PROMPT, "template_kwargs": {}, "eos_ids": [], "source": MODEL_CONFIG_FILE, "modalities": None}
    raise RuntimeError(f"No {CONTRACT_FILE} or {MODEL_CONFIG_FILE} in {folder}. Copy the whole adapter folder from the training notebook output.")


def check_modality(meta: Dict[str, Any], dataset_type: Optional[str]) -> None:
    """The model must not interpret data types it was never trained on (set INTERPRETER_ALLOW_UNTRAINED_MODALITIES=true to override)."""
    mods = meta.get("modalities")
    if mods and dataset_type and dataset_type not in mods and not _env_bool("INTERPRETER_ALLOW_UNTRAINED_MODALITIES", False):
        raise RuntimeError(f"The interpreter model was trained on {', '.join(mods)} only, not on '{dataset_type}'. No interpretation is given for this data type.")


def _pick_device() -> str:
    import torch
    want = _env("INTERPRETER_DEVICE", "auto").lower()
    if want in ("cpu", "cuda"):
        return want
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model() -> Dict[str, Any]:
    """Load base model + adapter once per process (merged for speed). Thread-safe. Raises RuntimeError with a readable message."""
    folder = adapter_dir()
    key = (str(folder), _env("INTERPRETER_BASE_MODEL"), _env("INTERPRETER_DEVICE", "auto"))
    if _BUNDLE.get("key") == key:
        return _BUNDLE
    with _LOAD_LOCK:
        if _BUNDLE.get("key") == key:
            return _BUNDLE
        if not folder.is_dir():
            raise RuntimeError(f"No interpreter model configured. Put the adapter folder at {folder} (or set INTERPRETER_ADAPTER_DIR), "
                               "or set INTERPRETER_ENDPOINT_NAME / INTERPRETER_URL to use a remote model.")
        meta = _read_meta(folder)
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise RuntimeError(f"Local interpreter needs extra packages ({e.name} is missing). Run: pip install -r requirements-llm.txt")
        try:
            device = _pick_device()
            if device == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
            base = _env("INTERPRETER_BASE_MODEL", meta["base_model"])
            tok = AutoTokenizer.from_pretrained(folder if (folder / "tokenizer_config.json").is_file() else base)
            rev = None if _env("INTERPRETER_BASE_MODEL") else meta["revision"]
            try:
                model = AutoModelForCausalLM.from_pretrained(base, revision=rev, dtype=dtype)
            except Exception:                         # same fallback as the training notebook (Qwen3.5 is a multimodal checkpoint)
                from transformers import AutoModelForImageTextToText
                model = AutoModelForImageTextToText.from_pretrained(base, revision=rev, dtype=dtype)
            model = PeftModel.from_pretrained(model, str(folder)).merge_and_unload()
            model = model.to(device).eval()
        except Exception as e:
            import transformers
            hint = f" (installed transformers {transformers.__version__}; Qwen3.5 needs >= 5)" if int(transformers.__version__.split(".")[0]) < 5 else ""
            raise RuntimeError(f"Could not load the interpreter model: {type(e).__name__}: {str(e)[:300]}{hint}")
        eos = sorted({int(i) for i in meta["eos_ids"] if i is not None} | ({int(tok.eos_token_id)} if tok.eos_token_id is not None else set()))
        _BUNDLE.clear()
        _BUNDLE.update(key=key, tok=tok, model=model, meta=meta, device=device, eos_ids=eos)
        log.info("Interpreter loaded: base=%s adapter=%s device=%s meta=%s", base, folder, device, meta["source"])
        return _BUNDLE


def warmup() -> None:
    """Optional: call at startup so the first user job does not pay the model load time."""
    if not remote_configured():
        load_model()


def _render(bundle: Dict[str, Any], payload: Dict[str, Any]) -> str:
    meta = bundle["meta"]
    msgs = [{"role": "system", "content": meta["system_prompt"]}, {"role": "user", "content": compact(payload)}]
    return bundle["tok"].apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **meta["template_kwargs"])


def _fit_prompt(bundle: Dict[str, Any], payload: Dict[str, Any]) -> str:
    """Render the prompt; drop the lowest-ranked feature rows until it fits the token budget."""
    budget = _env_int("INTERPRETER_MAX_PROMPT_TOKENS", 4096)
    tok, payload = bundle["tok"], dict(payload)
    while True:
        text = _render(bundle, payload)
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        if n <= budget:
            return text
        if not payload.get("features"):
            raise RuntimeError(f"The drift result is too large for the interpreter ({n} prompt tokens, limit {budget}). "
                               "Raise INTERPRETER_MAX_PROMPT_TOKENS if you really want to send it.")
        payload["features"] = payload["features"][:-1]
        payload["features_truncated"] = True


def _generate(bundle: Dict[str, Any], prompt: str) -> str:
    import torch
    tok, model = bundle["tok"], bundle["model"]
    max_new = _env_int("INTERPRETER_MAX_NEW_TOKENS", 1200)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(bundle["device"])
    with _GEN_LOCK, torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=bundle["eos_ids"] or None,
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    new = out[0, enc["input_ids"].shape[1]:]
    if len(new) and int(new[-1]) not in bundle["eos_ids"]:
        raise RuntimeError(f"The interpreter answer was cut off after {len(new)} tokens. Raise INTERPRETER_MAX_NEW_TOKENS.")
    return tok.decode(new, skip_special_tokens=True).strip()


def _run_local(payload: Dict[str, Any]) -> Dict[str, Any]:
    bundle = load_model()
    check_modality(bundle["meta"], payload.get("dataset_type"))
    raw = _generate(bundle, _fit_prompt(bundle, payload))
    parsed = extract_json(raw)
    if parsed is None:
        raise RuntimeError(f"The interpreter model did not return JSON. Start of its output: {raw[:200]!r}")
    return parsed


# --------------------------------------------------------------------------------------------- entry point used by the app
def interpret_drift(input_data: Dict[str, Any]) -> Dict[str, Any]:
    payload = prepare_input(input_data)
    if remote_configured():
        from models.llms.remote_client import invoke_remote
        parsed = invoke_remote(payload)
    else:
        parsed = _run_local(payload)
    return check_output(parsed, input_data)


# --------------------------------------------------------------------------------------------- setup helpers
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json", CONTRACT_FILE)


def install_adapter(src: str, dest: Optional[Path] = None) -> Path:
    """Put the notebook's adapter.zip (or an unzipped folder) where the app looks for it. Validates before replacing anything."""
    dest = Path(dest) if dest else adapter_dir()
    src_p = Path(src).expanduser()
    if not src_p.exists():
        raise RuntimeError(f"{src_p} does not exist")
    tmp = dest.parent / f".{dest.name}.incoming"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        if src_p.is_dir():
            shutil.copytree(src_p, tmp, dirs_exist_ok=True)
        elif zipfile.is_zipfile(src_p):
            with zipfile.ZipFile(src_p) as z:
                for n in z.namelist():
                    if n.startswith("/") or ".." in Path(n).parts:
                        raise RuntimeError(f"unsafe path in zip: {n}")
                z.extractall(tmp)
        else:
            raise RuntimeError("Give the adapter.zip from the training notebook, or its unzipped folder.")
        kids = list(tmp.iterdir())
        root = kids[0] if len(kids) == 1 and kids[0].is_dir() else tmp          # tolerate one wrapping folder
        missing = [f for f in ADAPTER_FILES if not (root / f).is_file()]
        if missing:
            raise RuntimeError(f"The adapter is incomplete, missing: {missing}. Use the whole adapter.zip from the notebook output.")
        _read_meta(root)                                                         # contract must parse
        shutil.rmtree(dest, ignore_errors=True)
        shutil.move(str(root), str(dest))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _BUNDLE.clear()                                                              # a running process reloads on the next job
    return dest


def check_setup() -> List[str]:
    """Human-readable status lines. A line starting with 'PROBLEM' means the interpreter will not work as configured."""
    from importlib import metadata, util
    out: List[str] = []
    if remote_configured():
        out.append(f"mode: remote ({'SageMaker endpoint ' + _env('INTERPRETER_ENDPOINT_NAME') if _env('INTERPRETER_ENDPOINT_NAME') else _env('INTERPRETER_URL')})")
        return out
    folder = adapter_dir()
    out.append(f"mode: local, adapter folder {folder}")
    if not folder.is_dir():
        return out + [f"PROBLEM no adapter there. Run: python -m models.llms.drift_interpreter --install-adapter adapter.zip"]
    missing = [f for f in ADAPTER_FILES if not (folder / f).is_file()]
    if missing:
        return out + [f"PROBLEM adapter folder is missing {missing}"]
    meta = _read_meta(folder)
    out.append(f"adapter ok: base model {meta['base_model']}, trained on {', '.join(meta['modalities']) if meta['modalities'] else 'unknown data types'}")
    versions = {}
    for pkg in ("torch", "transformers", "peft", "accelerate"):
        if util.find_spec(pkg) is None:
            out.append(f"PROBLEM '{pkg}' is not installed. Run: pip install -r requirements-llm.txt")
        else:
            versions[pkg] = metadata.version(pkg)
    if versions:
        out.append("packages: " + ", ".join(f"{k} {v}" for k, v in versions.items()))
    tv = versions.get("transformers")
    if tv and "qwen3.5" in str(meta["base_model"]).lower() and int(tv.split(".")[0]) < 5:
        out.append(f"PROBLEM transformers {tv} is too old for Qwen3.5 (needs >= 5). Run: pip install -r requirements-llm.txt")
    return out


# --------------------------------------------------------------------------------------------- command line
def _build_from_folders(dataset_type: str, reference: str, production: str) -> Dict[str, Any]:
    """Same steps and the same input as the app's pipeline: validate -> detect_drift -> build_llm_input."""
    from config import get_settings
    from services.drift_service import run_drift
    from services.llm_service import build_llm_input
    from services.validation_service import validate_dataset
    s = get_settings()
    validation = {n: validate_dataset(dataset_type, p) for n, p in (("reference", reference), ("production", production))}
    bad = [e for n in validation for e in validation[n]["errors"]]
    if bad:
        raise SystemExit("Validation failed:\n  " + "\n  ".join(bad))
    return build_llm_input(dataset_type, validation, run_drift(dataset_type, reference, production, s), s)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run the DriftGuard interpreter LLM on a drift detection result.")
    ap.add_argument("--type", choices=["tabular", "text", "vision", "timeseries", "audio"], help="dataset type (needed with --reference/--production, or when --input is a raw detect_drift result)")
    ap.add_argument("--reference", help="folder with the reference data")
    ap.add_argument("--production", help="folder with the production data")
    ap.add_argument("--input", help="JSON file: either the LLM input (has dataset_type) or a raw detect_drift() result")
    ap.add_argument("--save", help="write the interpretation JSON here")
    ap.add_argument("--install-adapter", metavar="ZIP_OR_FOLDER", help="copy the notebook's adapter.zip into the folder the app reads, then exit")
    ap.add_argument("--check", action="store_true", help="report whether the interpreter is ready (adapter files, packages, versions) without loading the model, then exit")
    a = ap.parse_args(argv)
    if a.install_adapter:
        try:
            print(f"Adapter installed in {install_adapter(a.install_adapter)}")
        except RuntimeError as e:
            print(f"Install failed: {e}", file=sys.stderr)
            return 1
        a.check = True
    if a.check:
        lines = check_setup()
        print("\n".join(lines))
        bad = any(l.startswith("PROBLEM") for l in lines)
        print("NOT READY" if bad else "READY")
        return 1 if bad else 0
    sys.path.insert(0, str(HERE.parents[1]))          # make `config`, `services`, ... importable when run with -m from anywhere
    if a.reference or a.production:
        if not (a.reference and a.production and a.type):
            ap.error("--reference, --production and --type go together")
        data = _build_from_folders(a.type, a.reference, a.production)
    elif a.input:
        data = json.loads(Path(a.input).read_text(encoding="utf-8"))
        if "dataset_type" not in data:                 # raw detect_drift() result
            if not a.type:
                ap.error("--type is required when --input is a raw detect_drift result")
            from config import get_settings
            from services.drift_service import normalize_result
            from services.llm_service import build_llm_input
            data = build_llm_input(a.type, {}, normalize_result(data), get_settings())
    else:
        ap.error("give --input FILE or --reference/--production/--type")
    try:
        result = interpret_drift(data)
    except Exception as e:
        print(f"Interpretation failed: {e}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if a.save:
        Path(a.save).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
