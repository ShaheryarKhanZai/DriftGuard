"""Helpers for calling a REMOTE interpreter model (SageMaker endpoint or HTTP service).

Use from your own drift_interpreter.py:

    from models.llms.remote_client import invoke_remote

    def interpret_drift(input_data: dict) -> dict:
        return invoke_remote(input_data)

Configuration (environment):
  INTERPRETER_ENDPOINT_NAME   SageMaker endpoint name (uses the task IAM role, region from AWS_REGION)
  INTERPRETER_URL             alternative: plain HTTP(S) URL that accepts POST JSON and returns the interpretation JSON
  INTERPRETER_TIMEOUT_S       default 60
Raises RuntimeError with a readable message on any failure (the app shows it and never invents an interpretation).
"""
import json
import os
from typing import Any, Dict


def invoke_remote(input_data: Dict[str, Any]) -> Dict[str, Any]:
    timeout = float(os.getenv("INTERPRETER_TIMEOUT_S", "60"))
    endpoint = os.getenv("INTERPRETER_ENDPOINT_NAME")
    url = os.getenv("INTERPRETER_URL")
    if endpoint:
        return _sagemaker(endpoint, input_data, timeout)
    if url:
        return _http(url, input_data, timeout)
    raise RuntimeError("No remote interpreter configured. Set INTERPRETER_ENDPOINT_NAME or INTERPRETER_URL.")


def _sagemaker(endpoint: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    try:
        import boto3
        from botocore.config import Config
        client = boto3.client("sagemaker-runtime", config=Config(read_timeout=timeout, retries={"max_attempts": 2}))
        resp = client.invoke_endpoint(EndpointName=endpoint, ContentType="application/json", Accept="application/json", Body=json.dumps(payload).encode())
        return json.loads(resp["Body"].read())
    except Exception as e:
        raise RuntimeError(f"SageMaker endpoint '{endpoint}' call failed: {type(e).__name__}: {str(e)[:200]}")


def _http(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception as e:
        raise RuntimeError(f"Interpreter service call failed: {type(e).__name__}: {str(e)[:200]}")
