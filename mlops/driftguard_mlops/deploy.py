"""Deploy a model package from the registry to a SageMaker real-time endpoint.

Safe rollout: new endpoint config + canary traffic shifting with CloudWatch alarm auto-rollback, then a golden-case
smoke test through the live endpoint. If the smoke test fails the previous config is restored.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import load_config
from .evaluate import run_golden
from .splits import read_jsonl

GOLDEN = str(Path(__file__).resolve().parents[1] / "golden" / "golden_cases.jsonl")


class DeployError(RuntimeError):
    pass


def _exists(sm, endpoint: str) -> Optional[Dict[str, Any]]:
    try:
        return sm.describe_endpoint(EndpointName=endpoint)
    except Exception as e:
        if "Could not find" in str(e) or "ValidationException" in type(e).__name__ or "ValidationException" in str(e):
            return None
        raise


def _wait_in_service(sm, endpoint: str, timeout_s: int = 3600, poll_s: int = 30) -> Dict[str, Any]:
    t0 = time.time()
    while True:
        d = sm.describe_endpoint(EndpointName=endpoint)
        if d["EndpointStatus"] == "InService":
            return d
        if d["EndpointStatus"] in ("Failed", "OutOfService"):
            raise DeployError(f"Endpoint {endpoint} is {d['EndpointStatus']}: {d.get('FailureReason', '')}")
        if time.time() - t0 > timeout_s:
            raise DeployError("Timed out waiting for endpoint")
        time.sleep(poll_s)


def smoke_test(runtime, endpoint: str, golden_path: str = GOLDEN) -> Dict[str, Any]:
    golden = read_jsonl(golden_path)
    preds = {}
    for g in golden:
        try:
            r = runtime.invoke_endpoint(EndpointName=endpoint, ContentType="application/json", Accept="application/json", Body=json.dumps(g["input"]).encode())
            preds[g["id"]] = {"parsed": json.loads(r["Body"].read())}
        except Exception as e:
            preds[g["id"]] = {"parsed": None, "error": str(e)[:200]}
    return run_golden(golden, preds)


def already_deployed(sm, package_arn: str, endpoint: str) -> bool:
    """True if this package was already rolled out to this endpoint (events can arrive twice, and the manual path also fires one)."""
    try:
        tags = {t["Key"]: t["Value"] for t in sm.list_tags(ResourceArn=package_arn).get("Tags", [])}
    except Exception:
        return False
    return tags.get("deployed_to") == endpoint


def deploy(package_arn: str, endpoint: str, role_arn: str, cfg: Dict[str, Any], alarms: List[str], sm, runtime, golden_path: str = GOLDEN,
           env: Optional[Dict[str, str]] = None, poll_s: int = 30) -> Dict[str, Any]:
    d = cfg["deploy"]
    pkg = sm.describe_model_package(ModelPackageName=package_arn)
    if pkg.get("ModelApprovalStatus") != "Approved":
        raise DeployError(f"Model package is {pkg.get('ModelApprovalStatus')}, not Approved")
    group = pkg.get("ModelPackageGroupName")
    if group and cfg.get("model_package_group") and group != cfg["model_package_group"]:
        raise DeployError(f"Model package belongs to group '{group}', expected '{cfg['model_package_group']}'")
    c = pkg["InferenceSpecification"]["Containers"][0]
    stamp = time.strftime("%Y%m%d%H%M%S")
    model_name = config_name = f"{endpoint}-{stamp}"
    sm.create_model(ModelName=model_name, ExecutionRoleArn=role_arn,
                    PrimaryContainer={"Image": c["Image"], "ModelDataUrl": c["ModelDataUrl"], "Environment": env or {}})
    sm.create_endpoint_config(EndpointConfigName=config_name, ProductionVariants=[{
        "VariantName": "AllTraffic", "ModelName": model_name, "InstanceType": d["instance_type"], "InitialInstanceCount": 1,
        "ContainerStartupHealthCheckTimeoutInSeconds": 900, "ModelDataDownloadTimeoutInSeconds": 900}])
    existing = _exists(sm, endpoint)
    previous = existing["EndpointConfigName"] if existing else None
    if existing is None:
        sm.create_endpoint(EndpointName=endpoint, EndpointConfigName=config_name)
    else:
        dc: Dict[str, Any] = {"BlueGreenUpdatePolicy": {
            "TrafficRoutingConfiguration": {"Type": "CANARY", "CanarySize": {"Type": "CAPACITY_PERCENT", "Value": d["canary_percent"]}, "WaitIntervalInSeconds": d["canary_wait_seconds"]},
            "TerminationWaitInSeconds": d["termination_wait_seconds"], "MaximumExecutionTimeoutInSeconds": 3600}}
        if alarms:
            dc["AutoRollbackConfiguration"] = {"Alarms": [{"AlarmName": a} for a in alarms]}
        sm.update_endpoint(EndpointName=endpoint, EndpointConfigName=config_name, DeploymentConfig=dc)
    final = _wait_in_service(sm, endpoint, poll_s=poll_s)
    if final["EndpointConfigName"] != config_name:
        raise DeployError("Deployment was rolled back automatically (an alarm fired or health checks failed)")
    result = smoke_test(runtime, endpoint, golden_path)
    if not result["all_passed"]:
        if previous:
            sm.update_endpoint(EndpointName=endpoint, EndpointConfigName=previous)
        raise DeployError(f"Smoke test failed ({result['passed']}/{result['total']}); " + ("restored previous config" if previous else "no previous config to restore") + f": {result['failures']}")
    try:
        sm.add_tags(ResourceArn=package_arn, Tags=[{"Key": "deployed_to", "Value": endpoint}, {"Key": "deployed_config", "Value": config_name}])
    except Exception:
        pass
    return {"endpoint": endpoint, "config": config_name, "previous_config": previous, "smoke": result}


def main(argv=None) -> int:
    import boto3
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-arn", required=True); ap.add_argument("--endpoint", required=True); ap.add_argument("--role-arn", required=True)
    ap.add_argument("--region", default=None); ap.add_argument("--alarms", default=""); ap.add_argument("--approve", action="store_true", help="mark the package Approved first")
    ap.add_argument("--skip-if-deployed", action="store_true", help="exit 0 without doing anything if this package is already on the endpoint")
    ap.add_argument("--config"); ap.add_argument("--base-model-env", default="")
    a = ap.parse_args(argv)
    sm = boto3.client("sagemaker", region_name=a.region)
    rt = boto3.client("sagemaker-runtime", region_name=a.region)
    if a.skip_if_deployed and already_deployed(sm, a.package_arn, a.endpoint):
        print(f"{a.package_arn} is already deployed to {a.endpoint}; nothing to do")
        return 0
    if a.approve:
        sm.update_model_package(ModelPackageArn=a.package_arn, ModelApprovalStatus="Approved", ApprovalDescription="approved via deploy workflow")
    try:
        res = deploy(a.package_arn, a.endpoint, a.role_arn, load_config(a.config), [x for x in a.alarms.split(",") if x], sm, rt)
    except DeployError as e:
        print(f"DEPLOY FAILED: {e}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
