"""Runs the fine-tuned DriftGuard interpreter LLM on drift detector output.

Entry point:
    interpret_drift(input_data: dict) -> dict

Supports:
    1. Remote inference through SageMaker or HTTP.
    2. Local inference using a Hugging Face base model and PEFT LoRA adapter.

The returned dictionary matches schemas.LLMInterpretation.
Any inference or validation failure raises an exception.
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
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

log = logging.getLogger("driftguard.interpreter")

HERE = Path(__file__).resolve().parent

CONTRACT_FILE = "driftguard_contract.json"
MODEL_CONFIG_FILE = "model_config.json"

REQUIRED_KEYS = (
    "overall_conclusion",
    "drift_assessment",
    "findings",
    "possible_causes",
    "recommendations",
    "limitations",
)

FALLBACK_SYSTEM_PROMPT = (
    "You interpret data drift detection results. You receive JSON with numeric drift results and metadata. "
    "Reply with ONE JSON object and nothing else, with keys: overall_conclusion (string), "
    "drift_assessment {drift_detected (bool), severity (string), confidence (string)}, "
    "findings (list), possible_causes (list), recommendations (list), limitations (list). "
    "Use only numbers and feature names that appear in the input. Never invent values. "
    "Keep the severity and the drift_detected flag consistent with the input. State uncertainty in limitations."
)

METADATA_NOT_IN_TRAINING = (
    "drift_type_methods",
    "inference_details",
    "experiment_id",
)

_LOAD_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()

_BUNDLE: Dict[str, Any] = {}


# =============================================================================
# Configuration
# =============================================================================

def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def adapter_dir() -> Path:
    return Path(
        _env(
            "INTERPRETER_ADAPTER_DIR",
            str(HERE / "adapter"),
        )
    ).expanduser()


def remote_configured() -> bool:
    return bool(
        _env("INTERPRETER_ENDPOINT_NAME")
        or _env("INTERPRETER_URL")
    )


# =============================================================================
# Shared helpers
# =============================================================================

def norm_sev(value: Any) -> str:
    """Normalize moderate and medium to the same severity."""
    value = str(value or "").lower()

    if value == "moderate":
        return "medium"

    return value


def compact(obj: Any) -> str:
    """Serialize JSON exactly as the training pipeline does."""
    return json.dumps(
        obj,
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=False,
    )


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first balanced JSON object from model output."""

    if not text:
        return None

    start = text.find("{")

    while start != -1:
        depth = 0
        in_string = False
        escaped = False

        for index in range(start, len(text)):
            char = text[index]

            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False

                continue

            if char == '"':
                in_string = True

            elif char == "{":
                depth += 1

            elif char == "}":
                depth -= 1

                if depth == 0:
                    try:
                        obj = json.loads(text[start:index + 1])

                        if isinstance(obj, dict):
                            return obj

                    except ValueError:
                        break

        start = text.find("{", start + 1)

    return None


def _score(feature: Dict[str, Any]) -> float:
    score = feature.get("score")

    if isinstance(score, (int, float)) and not isinstance(score, bool):
        return float(score)

    return 0.0


# =============================================================================
# Input preparation
# =============================================================================

def prepare_input(
    input_data: Dict[str, Any],
    max_features: Optional[int] = None,
    match_training_view: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Prepare the detector output for the LLM.

    Only the feature list and training-specific metadata are modified.
    Overall verdict, metrics, warnings and total_features are preserved.
    """

    if not isinstance(input_data, dict) or not input_data:
        raise ValueError(
            "interpret_drift needs the drift result dictionary "
            "built by llm_service.build_llm_input."
        )

    if match_training_view is None:
        match_training_view = _env_bool(
            "INTERPRETER_MATCH_TRAINING_VIEW",
            True,
        )

    out = dict(input_data)

    features = [
        feature
        for feature in (input_data.get("features") or [])
        if isinstance(feature, dict)
    ]

    out.setdefault("total_features", len(features))

    if not match_training_view:
        return out

    limit = (
        max_features
        if max_features is not None
        else _env_int("INTERPRETER_MAX_FEATURES", 7)
    )

    flagged = sorted(
        (
            feature
            for feature in features
            if feature.get("drift_detected")
        ),
        key=lambda feature: -_score(feature),
    )

    kept = flagged[:max(0, limit)]

    out["features"] = kept

    out["features_truncated"] = (
        bool(input_data.get("features_truncated"))
        or len(kept) < len(features)
    )

    metadata = input_data.get("metadata")

    if isinstance(metadata, dict):
        out["metadata"] = {
            key: value
            for key, value in metadata.items()
            if key not in METADATA_NOT_IN_TRAINING
        }

    return out


# =============================================================================
# Output validation
# =============================================================================

def check_output(
    parsed: Any,
    input_data: Dict[str, Any],
    enforce: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate the generated interpretation."""

    if not isinstance(parsed, dict):
        raise RuntimeError(
            "The interpreter model did not return a JSON object."
        )

    missing = [
        key
        for key in REQUIRED_KEYS
        if key not in parsed
    ]

    drift_assessment = parsed.get("drift_assessment")

    if (
        missing
        or not isinstance(drift_assessment, dict)
        or not isinstance(parsed.get("overall_conclusion"), str)
    ):
        raise RuntimeError(
            "The interpreter answer is missing required fields: "
            f"{missing or ['drift_assessment/overall_conclusion']}."
        )

    if enforce is None:
        enforce = _env_bool(
            "INTERPRETER_ENFORCE_CONSISTENCY",
            True,
        )

    overall = input_data.get("overall") or {}

    if not isinstance(overall, dict):
        overall = {}

    if enforce:

        expected_severity = overall.get("severity")
        actual_severity = drift_assessment.get("severity")

        if (
            expected_severity is not None
            and norm_sev(actual_severity) != norm_sev(expected_severity)
        ):
            raise RuntimeError(
                f"The interpreter answer says severity '{actual_severity}' "
                f"but the detector reported '{expected_severity}'. "
                "Answer discarded "
                "(set INTERPRETER_ENFORCE_CONSISTENCY=false to override)."
            )

        expected_drift = overall.get("drift_detected")
        actual_drift = drift_assessment.get("drift_detected")

        if (
            expected_drift is not None
            and bool(actual_drift) != bool(expected_drift)
        ):
            raise RuntimeError(
                "The interpreter answer contradicts the detector's "
                "drift_detected flag. Answer discarded "
                "(set INTERPRETER_ENFORCE_CONSISTENCY=false to override)."
            )

    return parsed


# =============================================================================
# Local model configuration
# =============================================================================

def _read_meta(folder: Path) -> Dict[str, Any]:
    """Read the training contract or the MLOps model configuration."""

    contract = folder / CONTRACT_FILE

    if contract.is_file():

        config = json.loads(
            contract.read_text(encoding="utf-8")
        )

        if not config.get("base_model"):
            raise RuntimeError(
                f"{CONTRACT_FILE} does not contain base_model."
            )

        return {
            "base_model": config["base_model"],
            "revision": config.get("base_model_revision"),
            "system_prompt": (
                config.get("system_prompt")
                or FALLBACK_SYSTEM_PROMPT
            ),
            "template_kwargs": config.get(
                "chat_template_kwargs",
                {"enable_thinking": False},
            ),
            "eos_ids": config.get("eos_ids") or [],
            "source": CONTRACT_FILE,
            "modalities": [
                modality
                for modality in config.get("modalities") or []
                if modality and modality != "unknown"
            ] or None,
        }

    model_config = folder / MODEL_CONFIG_FILE

    if model_config.is_file():

        config = json.loads(
            model_config.read_text(encoding="utf-8")
        )

        if not config.get("base_model_id"):
            raise RuntimeError(
                f"{MODEL_CONFIG_FILE} does not contain base_model_id."
            )

        return {
            "base_model": config["base_model_id"],
            "revision": None,
            "system_prompt": FALLBACK_SYSTEM_PROMPT,
            "template_kwargs": {},
            "eos_ids": [],
            "source": MODEL_CONFIG_FILE,
            "modalities": None,
        }

    raise RuntimeError(
        f"No {CONTRACT_FILE} or {MODEL_CONFIG_FILE} found in {folder}. "
        "Copy the complete adapter folder from the training output."
    )


def check_modality(
    meta: Dict[str, Any],
    dataset_type: Optional[str],
) -> None:
    """Reject data types the model was not trained to interpret."""

    modalities = meta.get("modalities")

    if (
        modalities
        and dataset_type
        and dataset_type not in modalities
        and not _env_bool(
            "INTERPRETER_ALLOW_UNTRAINED_MODALITIES",
            False,
        )
    ):
        raise RuntimeError(
            f"The interpreter model was trained on "
            f"{', '.join(modalities)} only, not on '{dataset_type}'. "
            "No interpretation is given for this data type."
        )


def _pick_device() -> str:
    import torch

    requested = _env(
        "INTERPRETER_DEVICE",
        "auto",
    ).lower()

    if requested == "cpu":
        return "cpu"

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "INTERPRETER_DEVICE=cuda was requested, "
                "but CUDA is not available."
            )

        return "cuda"

    return (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def _package_versions() -> str:
    """Get installed package versions without importing those packages."""

    from importlib import metadata

    packages = (
        "torch",
        "transformers",
        "peft",
        "accelerate",
    )

    versions = []

    for package in packages:
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = "not installed"

        versions.append(f"{package}={version}")

    return ", ".join(versions)


# =============================================================================
# Local model loading
# =============================================================================

def load_model() -> Dict[str, Any]:
    """
    Load the Hugging Face base model and LoRA adapter.

    The loaded model is cached for the lifetime of the process.
    Loading is thread-safe.
    """

    folder = adapter_dir()

    key = (
        str(folder),
        _env("INTERPRETER_BASE_MODEL"),
        _env("INTERPRETER_DEVICE", "auto"),
    )

    if _BUNDLE.get("key") == key:
        return _BUNDLE

    with _LOAD_LOCK:

        if _BUNDLE.get("key") == key:
            return _BUNDLE

        if not folder.is_dir():
            raise RuntimeError(
                f"No interpreter model configured. "
                f"Adapter folder not found: {folder}. "
                "Set INTERPRETER_ADAPTER_DIR or configure "
                "INTERPRETER_ENDPOINT_NAME / INTERPRETER_URL."
            )

        meta = _read_meta(folder)

        # ---------------------------------------------------------------------
        # 1. Import dependencies
        # ---------------------------------------------------------------------

        try:
            import torch
            import transformers

            from peft import PeftModel
            from transformers import AutoTokenizer

        except Exception as error:

            log.exception(
                "Failed to import local LLM dependencies."
            )

            raise RuntimeError(
                "LLM dependency import failed: "
                f"{type(error).__name__}: {error}. "
                f"Installed packages: {_package_versions()}. "
                "Check the full traceback in the backend logs."
            ) from error

        # ---------------------------------------------------------------------
        # 2. Select device and precision
        # ---------------------------------------------------------------------

        device = _pick_device()

        if device == "cuda":

            dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )

        else:
            dtype = torch.float32

        base = _env(
            "INTERPRETER_BASE_MODEL",
            meta["base_model"],
        )

        revision = (
            None
            if _env("INTERPRETER_BASE_MODEL")
            else meta.get("revision")
        )

        log.info(
            "Loading interpreter: base=%s adapter=%s device=%s dtype=%s",
            base,
            folder,
            device,
            dtype,
        )

        # ---------------------------------------------------------------------
        # 3. Load tokenizer
        # ---------------------------------------------------------------------

        try:

            tokenizer_source = (
                folder
                if (folder / "tokenizer_config.json").is_file()
                else base
            )

            tok = AutoTokenizer.from_pretrained(
                tokenizer_source
            )

            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token

        except Exception as error:

            log.exception(
                "Failed to load interpreter tokenizer."
            )

            raise RuntimeError(
                "Tokenizer loading failed: "
                f"{type(error).__name__}: {error}"
            ) from error

        # ---------------------------------------------------------------------
        # 4. Load base model
        # ---------------------------------------------------------------------

        try:

            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(
                base,
                revision=revision,
                dtype=dtype,
            )

            log.info(
                "Base model loaded using AutoModelForCausalLM."
            )

        except Exception as causal_error:

            log.warning(
                "AutoModelForCausalLM failed: %s: %s. "
                "Trying AutoModelForImageTextToText.",
                type(causal_error).__name__,
                causal_error,
            )

            try:

                from transformers import AutoModelForImageTextToText

                model = AutoModelForImageTextToText.from_pretrained(
                    base,
                    revision=revision,
                    dtype=dtype,
                )

                log.info(
                    "Base model loaded using AutoModelForImageTextToText."
                )

            except Exception as multimodal_error:

                log.exception(
                    "Both base-model loading methods failed."
                )

                raise RuntimeError(
                    "Could not load the Qwen base model. "
                    f"CausalLM error: {type(causal_error).__name__}: "
                    f"{causal_error}. "
                    f"ImageTextToText error: "
                    f"{type(multimodal_error).__name__}: "
                    f"{multimodal_error}. "
                    f"Installed packages: {_package_versions()}"
                ) from multimodal_error

        # ---------------------------------------------------------------------
        # 5. Load and merge LoRA adapter
        # ---------------------------------------------------------------------

        try:

            model = PeftModel.from_pretrained(
                model,
                str(folder),
            )

            model = model.merge_and_unload()

            log.info(
                "LoRA adapter loaded and merged successfully."
            )

        except Exception as error:

            log.exception(
                "Failed to load or merge LoRA adapter."
            )

            raise RuntimeError(
                "LoRA adapter loading failed: "
                f"{type(error).__name__}: {error}"
            ) from error

        # ---------------------------------------------------------------------
        # 6. Move model to selected device
        # ---------------------------------------------------------------------

        try:

            model = model.to(device)
            model.eval()

        except Exception as error:

            log.exception(
                "Failed to move interpreter model to device."
            )

            raise RuntimeError(
                "Model device initialization failed: "
                f"{type(error).__name__}: {error}"
            ) from error

        # ---------------------------------------------------------------------
        # 7. Collect EOS token IDs
        # ---------------------------------------------------------------------

        eos_ids = {
            int(token_id)
            for token_id in meta.get("eos_ids", [])
            if token_id is not None
        }

        if tok.eos_token_id is not None:
            eos_ids.add(int(tok.eos_token_id))

        eos_ids = sorted(eos_ids)

        # ---------------------------------------------------------------------
        # 8. Cache model
        # ---------------------------------------------------------------------

        _BUNDLE.clear()

        _BUNDLE.update(
            key=key,
            tok=tok,
            model=model,
            meta=meta,
            device=device,
            eos_ids=eos_ids,
        )

        log.info(
            "Interpreter ready: base=%s adapter=%s device=%s "
            "transformers=%s peft=%s",
            base,
            folder,
            device,
            transformers.__version__,
            __import__("peft").__version__,
        )

        return _BUNDLE


def warmup() -> None:
    """Optionally load the local model during application startup."""

    if not remote_configured():
        load_model()


# =============================================================================
# Prompt construction
# =============================================================================

def _render(
    bundle: Dict[str, Any],
    payload: Dict[str, Any],
) -> str:

    meta = bundle["meta"]

    messages = [
        {
            "role": "system",
            "content": meta["system_prompt"],
        },
        {
            "role": "user",
            "content": compact(payload),
        },
    ]

    return bundle["tok"].apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **meta["template_kwargs"],
    )


def _fit_prompt(
    bundle: Dict[str, Any],
    payload: Dict[str, Any],
) -> str:
    """
    Render the prompt and remove lowest-ranked feature rows
    until it fits the configured token budget.
    """

    budget = _env_int(
        "INTERPRETER_MAX_PROMPT_TOKENS",
        4096,
    )

    tok = bundle["tok"]
    payload = dict(payload)

    while True:

        prompt = _render(bundle, payload)

        token_count = len(
            tok(
                prompt,
                add_special_tokens=False,
            )["input_ids"]
        )

        if token_count <= budget:
            return prompt

        features = payload.get("features") or []

        if not features:
            raise RuntimeError(
                f"The drift result is too large for the interpreter "
                f"({token_count} prompt tokens, limit {budget}). "
                "Raise INTERPRETER_MAX_PROMPT_TOKENS if required."
            )

        payload["features"] = features[:-1]
        payload["features_truncated"] = True


# =============================================================================
# Text generation
# =============================================================================

def _generate(
    bundle: Dict[str, Any],
    prompt: str,
) -> str:

    import torch

    tok = bundle["tok"]
    model = bundle["model"]

    max_new_tokens = _env_int(
        "INTERPRETER_MAX_NEW_TOKENS",
        1200,
    )

    encoded = tok(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(bundle["device"])

    with _GEN_LOCK, torch.no_grad():

        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=bundle["eos_ids"] or None,
            pad_token_id=(
                tok.pad_token_id
                if tok.pad_token_id is not None
                else tok.eos_token_id
            ),
        )

    prompt_length = encoded["input_ids"].shape[1]

    generated_tokens = output[0, prompt_length:]

    if (
        len(generated_tokens)
        and bundle["eos_ids"]
        and int(generated_tokens[-1]) not in bundle["eos_ids"]
    ):
        raise RuntimeError(
            f"The interpreter answer was cut off after "
            f"{len(generated_tokens)} tokens. "
            "Raise INTERPRETER_MAX_NEW_TOKENS."
        )

    return tok.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()


# =============================================================================
# Local inference
# =============================================================================

def _run_local(
    payload: Dict[str, Any],
) -> Dict[str, Any]:

    bundle = load_model()

    check_modality(
        bundle["meta"],
        payload.get("dataset_type"),
    )

    prompt = _fit_prompt(
        bundle,
        payload,
    )

    raw = _generate(
        bundle,
        prompt,
    )

    parsed = extract_json(raw)

    if parsed is None:
        raise RuntimeError(
            "The interpreter model did not return valid JSON. "
            f"Start of its output: {raw[:200]!r}"
        )

    return parsed


# =============================================================================
# Main application entry point
# =============================================================================

def interpret_drift(
    input_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Interpret a drift detection result.

    Remote inference takes priority over local inference.
    """

    payload = prepare_input(input_data)

    if remote_configured():

        from models.llms.remote_client import invoke_remote

        parsed = invoke_remote(payload)

    else:

        parsed = _run_local(payload)

    return check_output(
        parsed,
        input_data,
    )


# =============================================================================
# Adapter installation
# =============================================================================

ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer_config.json",
    CONTRACT_FILE,
)


def install_adapter(
    src: str,
    dest: Optional[Path] = None,
) -> Path:
    """
    Install an adapter ZIP or unzipped folder.

    The existing adapter is replaced only after the new adapter
    passes validation.
    """

    dest = Path(dest) if dest else adapter_dir()

    src_path = Path(src).expanduser()

    if not src_path.exists():
        raise RuntimeError(
            f"{src_path} does not exist."
        )

    tmp = dest.parent / f".{dest.name}.incoming"

    shutil.rmtree(
        tmp,
        ignore_errors=True,
    )

    tmp.mkdir(parents=True)

    try:

        if src_path.is_dir():

            shutil.copytree(
                src_path,
                tmp,
                dirs_exist_ok=True,
            )

        elif zipfile.is_zipfile(src_path):

            with zipfile.ZipFile(src_path) as archive:

                for member in archive.namelist():

                    normalized = member.replace("\\", "/")
                    path = PurePosixPath(normalized)

                    if (
                        path.is_absolute()
                        or ".." in path.parts
                        or (path.parts and ":" in path.parts[0])
                    ):
                        raise RuntimeError(
                            f"Unsafe path in adapter ZIP: {member}"
                        )

                archive.extractall(tmp)

        else:

            raise RuntimeError(
                "Provide adapter.zip from the training notebook "
                "or its unzipped adapter folder."
            )

        children = list(tmp.iterdir())

        root = (
            children[0]
            if len(children) == 1 and children[0].is_dir()
            else tmp
        )

        missing = [
            filename
            for filename in ADAPTER_FILES
            if not (root / filename).is_file()
        ]

        if missing:
            raise RuntimeError(
                f"The adapter is incomplete. Missing: {missing}. "
                "Use the complete adapter ZIP from the notebook."
            )

        # Validate the contract before replacing the current adapter.
        _read_meta(root)

        backup = dest.parent / f".{dest.name}.previous"

        shutil.rmtree(
            backup,
            ignore_errors=True,
        )

        if dest.exists():
            shutil.move(
                str(dest),
                str(backup),
            )

        try:

            shutil.move(
                str(root),
                str(dest),
            )

        except Exception:

            if backup.exists() and not dest.exists():
                shutil.move(
                    str(backup),
                    str(dest),
                )

            raise

        shutil.rmtree(
            backup,
            ignore_errors=True,
        )

    finally:

        shutil.rmtree(
            tmp,
            ignore_errors=True,
        )

    _BUNDLE.clear()

    return dest


# =============================================================================
# Setup diagnostics
# =============================================================================

def check_setup() -> List[str]:
    """
    Check whether the interpreter is configured.

    This does not load the actual model.
    """

    from importlib import metadata, util

    output: List[str] = []

    if remote_configured():

        endpoint = _env("INTERPRETER_ENDPOINT_NAME")

        if endpoint:
            output.append(
                f"mode: remote (SageMaker endpoint {endpoint})"
            )
        else:
            output.append(
                f"mode: remote ({_env('INTERPRETER_URL')})"
            )

        return output

    folder = adapter_dir()

    output.append(
        f"mode: local, adapter folder {folder}"
    )

    if not folder.is_dir():

        return output + [
            "PROBLEM no adapter found. Run: "
            "python -m models.llms.drift_interpreter "
            "--install-adapter adapter.zip"
        ]

    missing = [
        filename
        for filename in ADAPTER_FILES
        if not (folder / filename).is_file()
    ]

    if missing:

        return output + [
            f"PROBLEM adapter folder is missing {missing}"
        ]

    try:

        meta = _read_meta(folder)

    except Exception as error:

        return output + [
            f"PROBLEM invalid adapter contract: {error}"
        ]

    output.append(
        f"adapter ok: base model {meta['base_model']}, "
        f"trained on {', '.join(meta['modalities']) if meta['modalities'] else 'unknown data types'}"
    )

    versions = {}

    for package in (
        "torch",
        "transformers",
        "peft",
        "accelerate",
    ):

        if util.find_spec(package) is None:

            output.append(
                f"PROBLEM '{package}' is not installed. "
                "Run: pip install -r requirements-llm.txt"
            )

        else:

            try:
                versions[package] = metadata.version(package)

            except metadata.PackageNotFoundError:
                versions[package] = "unknown"

    if versions:

        output.append(
            "packages: "
            + ", ".join(
                f"{package} {version}"
                for package, version in versions.items()
            )
        )

    transformers_version = versions.get("transformers")

    if transformers_version:

        try:
            major_version = int(
                transformers_version.split(".")[0]
            )

        except ValueError:
            major_version = 0

        if (
            "qwen3.5" in str(meta["base_model"]).lower()
            and major_version < 5
        ):

            output.append(
                f"PROBLEM transformers {transformers_version} "
                "is too old for Qwen3.5 (needs >= 5). "
                "Run: pip install -r requirements-llm.txt"
            )

    return output


# =============================================================================
# CLI helpers
# =============================================================================

def _build_from_folders(
    dataset_type: str,
    reference: str,
    production: str,
) -> Dict[str, Any]:
    """
    Run the same pipeline used by the application:
    validate -> detect drift -> build LLM input.
    """

    from config import get_settings
    from services.drift_service import run_drift
    from services.llm_service import build_llm_input
    from services.validation_service import validate_dataset

    settings = get_settings()

    validation = {
        name: validate_dataset(dataset_type, path)
        for name, path in (
            ("reference", reference),
            ("production", production),
        )
    }

    errors = [
        error
        for name in validation
        for error in validation[name]["errors"]
    ]

    if errors:

        raise SystemExit(
            "Validation failed:\n  "
            + "\n  ".join(errors)
        )

    drift_result = run_drift(
        dataset_type,
        reference,
        production,
        settings,
    )

    return build_llm_input(
        dataset_type,
        validation,
        drift_result,
        settings,
    )


# =============================================================================
# CLI
# =============================================================================

def main(
    argv: Optional[List[str]] = None,
) -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Run the DriftGuard interpreter LLM "
            "on a drift detection result."
        )
    )

    parser.add_argument(
        "--type",
        choices=[
            "tabular",
            "text",
            "vision",
            "timeseries",
            "audio",
        ],
        help="Dataset type.",
    )

    parser.add_argument(
        "--reference",
        help="Folder containing reference data.",
    )

    parser.add_argument(
        "--production",
        help="Folder containing production data.",
    )

    parser.add_argument(
        "--input",
        help="JSON file containing the LLM input or raw drift result.",
    )

    parser.add_argument(
        "--save",
        help="Save interpretation JSON to this path.",
    )

    parser.add_argument(
        "--install-adapter",
        metavar="ZIP_OR_FOLDER",
        help="Install an adapter ZIP or folder.",
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Check configuration without loading the model.",
    )

    args = parser.parse_args(argv)

    # -------------------------------------------------------------------------
    # Install adapter
    # -------------------------------------------------------------------------

    if args.install_adapter:

        try:

            installed = install_adapter(
                args.install_adapter
            )

            print(
                f"Adapter installed in {installed}"
            )

        except Exception as error:

            print(
                f"Install failed: {error}",
                file=sys.stderr,
            )

            return 1

        args.check = True

    # -------------------------------------------------------------------------
    # Check setup
    # -------------------------------------------------------------------------

    if args.check:

        try:

            lines = check_setup()

            print("\n".join(lines))

            problem = any(
                line.startswith("PROBLEM")
                for line in lines
            )

            print(
                "NOT READY"
                if problem
                else "READY"
            )

            return 1 if problem else 0

        except Exception as error:

            print(
                f"Setup check failed: {error}",
                file=sys.stderr,
            )

            return 1

    # -------------------------------------------------------------------------
    # Ensure backend imports work when launched from another directory
    # -------------------------------------------------------------------------

    sys.path.insert(
        0,
        str(HERE.parents[1]),
    )

    # -------------------------------------------------------------------------
    # Build input from reference and production folders
    # -------------------------------------------------------------------------

    if args.reference or args.production:

        if not (
            args.reference
            and args.production
            and args.type
        ):

            parser.error(
                "--reference, --production and --type must be supplied together."
            )

        data = _build_from_folders(
            args.type,
            args.reference,
            args.production,
        )

    # -------------------------------------------------------------------------
    # Read input JSON
    # -------------------------------------------------------------------------

    elif args.input:

        data = json.loads(
            Path(args.input).read_text(
                encoding="utf-8"
            )
        )

        # Raw detect_drift() result needs to be converted to LLM input.
        if "dataset_type" not in data:

            if not args.type:

                parser.error(
                    "--type is required when --input contains "
                    "a raw detect_drift result."
                )

            from config import get_settings
            from services.drift_service import normalize_result
            from services.llm_service import build_llm_input

            data = build_llm_input(
                args.type,
                {},
                normalize_result(data),
                get_settings(),
            )

    else:

        parser.error(
            "Provide --input FILE or "
            "--reference/--production/--type."
        )

    # -------------------------------------------------------------------------
    # Run interpreter
    # -------------------------------------------------------------------------

    try:

        result = interpret_drift(data)

    except Exception as error:

        log.exception(
            "Drift interpretation failed."
        )

        print(
            f"Interpretation failed: {error}",
            file=sys.stderr,
        )

        return 1

    # -------------------------------------------------------------------------
    # Output
    # -------------------------------------------------------------------------

    result_text = json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    )

    if args.save:

        Path(args.save).write_text(
            result_text,
            encoding="utf-8",
        )

    print(result_text)

    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    raise SystemExit(main())