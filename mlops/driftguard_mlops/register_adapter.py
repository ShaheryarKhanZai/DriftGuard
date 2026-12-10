"""Put an adapter trained outside the SageMaker pipeline (the Kaggle notebook) into the model registry.

    python -m driftguard_mlops.cli register-adapter --adapter adapter.zip \\
        --s3-prefix s3://<ml-bucket>/ct/adapters --inference-image <ecr>/driftguard/serving:<tag>

The package is created as PendingManualApproval. Approving it (SageMaker Studio, console or
`aws sagemaker update-model-package --model-approval-status Approved`) starts the automatic rollout (docs/MLOPS.md).
"""
import hashlib
import json
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

REQUIRED = ("adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json", "driftguard_contract.json")
CONTRACT_KEYS = ("base_model", "system_prompt", "eos_ids")


class AdapterError(ValueError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unpack(adapter: str, work: Path, s3) -> Path:
    src = adapter
    if adapter.startswith("s3://"):
        bucket, _, key = adapter[5:].partition("/")
        src = str(work / Path(key).name)
        s3.download_file(bucket, key, src)
    p = Path(src)
    if p.is_dir():
        return p
    if p.suffix != ".zip":
        raise AdapterError("--adapter must be a folder or the adapter.zip written by the notebook")
    out = work / "adapter"
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if n.startswith("/") or ".." in Path(n).parts:
                raise AdapterError(f"unsafe path in zip: {n}")
        z.extractall(out)
    kids = [k for k in out.iterdir()]
    return kids[0] if len(kids) == 1 and kids[0].is_dir() else out      # tolerate one wrapping folder


def check_adapter(folder: Path) -> Dict[str, Any]:
    missing = [f for f in REQUIRED if not (folder / f).is_file()]
    if missing:
        raise AdapterError(f"adapter folder is missing {missing}. Use the whole adapter.zip from the training notebook output.")
    contract = json.loads((folder / "driftguard_contract.json").read_text(encoding="utf-8"))
    bad = [k for k in CONTRACT_KEYS if not contract.get(k)]
    if bad:
        raise AdapterError(f"driftguard_contract.json lacks {bad}")
    return contract


def make_model_tar(folder: Path, out: Path) -> Path:
    """SageMaker unpacks model.tar.gz into /opt/ml/model, so the files must sit at the archive root."""
    with tarfile.open(out, "w:gz") as t:
        for f in sorted(folder.iterdir()):
            if f.is_file():
                t.add(f, arcname=f.name)
    return out


def register_adapter(adapter: str, s3_prefix: str, inference_image: str, registry, s3, metrics: Optional[Dict[str, Any]] = None,
                     git_sha: str = "") -> Dict[str, str]:
    if not s3_prefix.startswith("s3://"):
        raise AdapterError("--s3-prefix must look like s3://bucket/prefix")
    if not inference_image:
        raise AdapterError("--inference-image is required (the serving image in ECR)")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        folder = _unpack(adapter, work, s3)
        contract = check_adapter(folder)
        weights_sha = _sha256(folder / "adapter_model.safetensors")[:16]
        tar = make_model_tar(folder, work / "model.tar.gz")
        bucket, _, prefix = s3_prefix[5:].partition("/")
        key = f"{prefix.strip('/')}/{weights_sha}/model.tar.gz".lstrip("/")
        s3.upload_file(str(tar), bucket, key, ExtraArgs={"ServerSideEncryption": "AES256"})
    uri = f"s3://{bucket}/{key}"
    registry.ensure_group()
    arn = registry.register(uri, metrics or {}, {"passed": None, "note": "trained in the notebook; approval in the registry is the gate"},
                            {"base_model_id": contract["base_model"]},
                            {"source": "notebook", "git_sha": git_sha, "adapter_sha256_16": weights_sha, "dataset_sha256_16": str(contract.get("dataset_sha256", ""))[:16],
                             "modalities": ",".join(contract.get("modalities") or [])},
                            inference_image=inference_image)
    return {"package_arn": arn, "model_data": uri}
