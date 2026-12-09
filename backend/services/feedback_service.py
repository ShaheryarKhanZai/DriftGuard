"""Stores user feedback and (opt-in) interpretation records for continuous training.

Local directory by default; set FEEDBACK_S3_URI=s3://bucket/prefix to write to S3 instead.
Raw datasets are never stored: only numeric drift summaries, feature names and model output.
"""
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

from config import Settings


def _key(kind: str) -> str:
    now = datetime.now(timezone.utc)
    return f"{kind}/{now:%Y/%m/%d}/{now:%H%M%S}_{uuid.uuid4().hex[:8]}.json"


def store(kind: str, payload: Dict[str, Any], settings: Settings) -> str:
    """Write one JSON record. Returns its location. Raises on failure (callers decide whether to ignore)."""
    body = json.dumps({"created_at": datetime.now(timezone.utc).isoformat(), "kind": kind, **payload}, default=str)
    key = _key(kind)
    if settings.feedback_s3_uri:
        import boto3
        uri = settings.feedback_s3_uri.rstrip("/")
        bucket, _, prefix = uri[len("s3://"):].partition("/")
        full = f"{prefix}/{key}".lstrip("/")
        boto3.client("s3").put_object(Bucket=bucket, Key=full, Body=body.encode(), ContentType="application/json", ServerSideEncryption="AES256")
        return f"s3://{bucket}/{full}"
    path = settings.feedback_dir / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return str(path)
