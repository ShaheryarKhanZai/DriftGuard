"""Model registry. LocalRegistry (JSON files) for CI and laptops, SageMakerRegistry for AWS.

A model package carries: where the artifact is, the metrics it was approved on, the gate report,
the training parameters and the git sha. Status flow: PendingManualApproval -> Approved | Rejected.
"""
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class LocalRegistry:
    def __init__(self, root: str, group: str):
        self.dir = Path(root) / group
        self.dir.mkdir(parents=True, exist_ok=True)

    def register(self, artifact_uri: str, metrics: Dict[str, Any], gate: Dict[str, Any], params: Dict[str, Any],
                 meta: Optional[Dict[str, Any]] = None) -> str:
        version = len(list(self.dir.glob("*.json"))) + 1
        pid = f"{version:04d}"
        rec = {"id": pid, "version": version, "status": "PendingManualApproval", "created_at": time.time(), "artifact_uri": artifact_uri,
               "metrics": metrics, "gate": gate, "params": params, "meta": meta or {}}
        (self.dir / f"{pid}.json").write_text(json.dumps(rec, indent=2))
        return pid

    def get(self, pid: str) -> Dict[str, Any]:
        return json.loads((self.dir / f"{pid}.json").read_text())

    def list(self) -> List[Dict[str, Any]]:
        return [json.loads(p.read_text()) for p in sorted(self.dir.glob("*.json"))]

    def set_status(self, pid: str, status: str, note: str = "") -> None:
        rec = self.get(pid)
        rec["status"], rec["status_note"] = status, note
        (self.dir / f"{pid}.json").write_text(json.dumps(rec, indent=2))

    def champion(self) -> Optional[Dict[str, Any]]:
        approved = [r for r in self.list() if r["status"] == "Approved"]
        return approved[-1] if approved else None

    def champion_metrics(self) -> Optional[Dict[str, Any]]:
        c = self.champion()
        return c["metrics"] if c else None


class SageMakerRegistry:
    """SageMaker Model Registry. `inference_image` is the serving container, `artifact_uri` the model.tar.gz."""

    def __init__(self, group: str, region: Optional[str] = None, client=None, s3=None):
        import boto3
        self.group = group
        self.sm = client or boto3.client("sagemaker", region_name=region)
        self._s3 = s3
        self.region = region

    def ensure_group(self, description: str = "DriftGuard interpreter model") -> None:
        try:
            self.sm.describe_model_package_group(ModelPackageGroupName=self.group)
        except Exception:
            self.sm.create_model_package_group(ModelPackageGroupName=self.group, ModelPackageGroupDescription=description)

    def register(self, artifact_uri: str, metrics: Dict[str, Any], gate: Dict[str, Any], params: Dict[str, Any],
                 meta: Optional[Dict[str, Any]] = None, inference_image: str = "", metrics_s3_uri: str = "") -> str:
        meta = meta or {}
        kw: Dict[str, Any] = dict(
            ModelPackageGroupName=self.group,
            ModelPackageDescription=f"gate_passed={gate.get('passed')} severity_match={metrics.get('severity_match_rate')}",
            ModelApprovalStatus="PendingManualApproval",
            InferenceSpecification={"Containers": [{"Image": inference_image, "ModelDataUrl": artifact_uri}],
                                    "SupportedContentTypes": ["application/json"], "SupportedResponseMIMETypes": ["application/json"]},
            CustomerMetadataProperties={k: str(v)[:256] for k, v in {**meta, **{p: params[p] for p in ("base_model_id", "epochs", "learning_rate") if p in params}}.items()},
        )
        if metrics_s3_uri:
            kw["ModelMetrics"] = {"ModelQuality": {"Statistics": {"ContentType": "application/json", "S3Uri": metrics_s3_uri}}}
        return self.sm.create_model_package(**kw)["ModelPackageArn"]

    def set_status(self, arn: str, status: str, note: str = "") -> None:
        self.sm.update_model_package(ModelPackageArn=arn, ModelApprovalStatus=status, ApprovalDescription=note[:1024])

    def get(self, arn: str) -> Dict[str, Any]:
        return self.sm.describe_model_package(ModelPackageName=arn)

    def champion(self) -> Optional[Dict[str, Any]]:
        r = self.sm.list_model_packages(ModelPackageGroupName=self.group, ModelApprovalStatus="Approved", SortBy="CreationTime", SortOrder="Descending", MaxResults=1)
        items = r.get("ModelPackageSummaryList", [])
        return self.get(items[0]["ModelPackageArn"]) if items else None

    def champion_metrics(self) -> Optional[Dict[str, Any]]:
        c = self.champion()
        if not c:
            return None
        uri = (((c.get("ModelMetrics") or {}).get("ModelQuality") or {}).get("Statistics") or {}).get("S3Uri")
        if not uri:
            return None
        import boto3
        s3 = self._s3 or boto3.client("s3", region_name=self.region)
        bucket, _, key = uri[len("s3://"):].partition("/")
        doc = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
        return doc.get("metrics", doc)

    def champion_trained_at(self) -> Optional[str]:
        c = self.champion()
        return c.get("CreationTime").isoformat() if c and hasattr(c.get("CreationTime"), "isoformat") else None


def make_registry(kind: str, group: str, root: str = "registry", region: Optional[str] = None):
    if kind == "sagemaker":
        return SageMakerRegistry(group, region)
    return LocalRegistry(root, group)
