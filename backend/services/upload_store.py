"""Keeps a copy of every uploaded input (ZIP or plain files) in S3.

Enabled by UPLOADS_S3_URI=s3://bucket/prefix (empty = off, nothing is stored). Layout:

    <prefix>/<dataset_type>/<yyyy>/<mm>/<dd>/<job_id>/reference/<file>
    <prefix>/<dataset_type>/<yyyy>/<mm>/<dd>/<job_id>/production/<file>
    <prefix>/<dataset_type>/<yyyy>/<mm>/<dd>/<job_id>/manifest.json     (written last: it marks the copy as complete)

These are the users' RAW datasets. The bucket is private and encrypted, and a lifecycle rule deletes them
(infra/terraform: uploads_retention_days). A storage failure never fails the drift job.
"""
import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from config import Settings

log = logging.getLogger("drift.uploads")


def enabled(settings: Settings) -> bool:
    return bool(settings.uploads_s3_uri)


def _clean(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(name or "file").name)[:120] or "file"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def store_job_inputs(job_id: str, dataset_type: str, sources: Dict[str, str], meta: Dict[str, Any], settings: Settings, s3=None) -> Dict[str, Any]:
    """Upload the original files of one job. Never raises; returns {"status": "stored"|"failed"|"disabled", ...}."""
    if not enabled(settings):
        return {"status": "disabled"}
    try:
        if s3 is None:
            import boto3
            s3 = boto3.client("s3")
        bucket, _, prefix = settings.uploads_s3_uri[len("s3://"):].partition("/")
        now = datetime.now(timezone.utc)
        base = f"{prefix.strip('/')}/{dataset_type}/{now:%Y/%m/%d}/{job_id}".lstrip("/")
        extra = {"ServerSideEncryption": "AES256"}
        files: List[Dict[str, Any]] = []
        for role in ("reference", "production"):
            src = Path(sources[role])
            items = sorted(p for p in src.iterdir() if p.is_file()) if src.is_dir() else [src]
            for p in items:
                name = _clean(p.name if src.is_dir() else (meta.get(role, {}).get("name") or p.name))
                key = f"{base}/{role}/{name}"
                s3.upload_file(str(p), bucket, key, ExtraArgs=extra)
                files.append({"role": role, "key": key, "size_bytes": p.stat().st_size, "sha256": _sha256(p)})
        manifest = {"job_id": job_id, "dataset_type": dataset_type, "stored_at": now.isoformat(), "app_version": settings.app_version, "files": files}
        s3.put_object(Bucket=bucket, Key=f"{base}/manifest.json", Body=json.dumps(manifest, indent=2).encode(), ContentType="application/json", **extra)
        return {"status": "stored", "location": f"s3://{bucket}/{base}/", "n_files": len(files)}
    except Exception as e:                       # storage is best effort: the user's drift report must not depend on it
        log.warning("Storing uploads for job %s failed: %s: %s", job_id, type(e).__name__, str(e)[:200])
        return {"status": "failed", "error": f"{type(e).__name__}: {str(e)[:200]}"}
