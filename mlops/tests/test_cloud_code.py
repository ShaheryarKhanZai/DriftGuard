"""Tests for the AWS-facing code using fakes. These check our logic and API usage, not AWS itself."""
import json
from unittest import mock

import pytest

from driftguard_mlops import baseline, deploy
from driftguard_mlops.config import load_config

CFG = load_config()
GOLDEN = deploy.GOLDEN


class FakeSM:
    def __init__(self, existing=None, rolled_back=False, status="Approved"):
        self.calls, self.existing, self.rolled_back, self.status, self.cfgs = [], existing, rolled_back, status, []
        self.live = existing        # config the endpoint is serving right now

    def describe_model_package(self, **kw):
        return {"ModelApprovalStatus": self.status, "InferenceSpecification": {"Containers": [{"Image": "img:1", "ModelDataUrl": "s3://b/m.tar.gz"}]}}

    def create_model(self, **kw): self.calls.append(("create_model", kw))
    def create_endpoint_config(self, **kw): self.calls.append(("create_endpoint_config", kw)); self.cfgs.append(kw["EndpointConfigName"])

    def describe_endpoint(self, **kw):
        if self.live is None:
            raise Exception("ValidationException: Could not find endpoint")
        return {"EndpointStatus": "InService", "EndpointConfigName": self.live}

    def create_endpoint(self, **kw): self.calls.append(("create_endpoint", kw)); self.live = kw["EndpointConfigName"]

    def update_endpoint(self, **kw):
        self.calls.append(("update_endpoint", kw))
        if not self.rolled_back:
            self.live = kw["EndpointConfigName"]
    def add_tags(self, **kw): self.calls.append(("add_tags", kw))


class FakeRuntime:
    def __init__(self, good=True): self.good = good
    def invoke_endpoint(self, **kw):
        inp = json.loads(kw["Body"])
        out = baseline.interpret(inp)
        if not self.good:
            out["drift_assessment"]["severity"] = "critical" if out["drift_assessment"]["severity"] != "critical" else "none"
        return {"Body": mock.MagicMock(read=lambda: json.dumps(out).encode())}


def test_first_deploy_creates_endpoint():
    sm = FakeSM(existing=None)
    r = deploy.deploy("arn:pkg", "ep", "arn:role", CFG, ["alarm-a"], sm, FakeRuntime(), GOLDEN, poll_s=0)
    names = [c[0] for c in sm.calls]
    assert "create_endpoint" in names and "update_endpoint" not in names and r["smoke"]["all_passed"] and r["previous_config"] is None


def test_update_uses_canary_and_alarm_rollback():
    sm = FakeSM(existing="old-config")
    deploy.deploy("arn:pkg", "ep", "arn:role", CFG, ["alarm-a", "alarm-b"], sm, FakeRuntime(), GOLDEN, poll_s=0)
    kw = dict(sm.calls)["update_endpoint"]
    p = kw["DeploymentConfig"]["BlueGreenUpdatePolicy"]["TrafficRoutingConfiguration"]
    assert p["Type"] == "CANARY" and p["CanarySize"]["Value"] == CFG["deploy"]["canary_percent"]
    assert [a["AlarmName"] for a in kw["DeploymentConfig"]["AutoRollbackConfiguration"]["Alarms"]] == ["alarm-a", "alarm-b"]


def test_unapproved_package_is_refused():
    with pytest.raises(deploy.DeployError, match="not Approved"):
        deploy.deploy("arn:pkg", "ep", "arn:role", CFG, [], FakeSM(status="PendingManualApproval"), FakeRuntime(), GOLDEN, poll_s=0)


def test_automatic_rollback_is_detected():
    with pytest.raises(deploy.DeployError, match="rolled back"):
        deploy.deploy("arn:pkg", "ep", "arn:role", CFG, [], FakeSM(existing="old", rolled_back=True), FakeRuntime(), GOLDEN, poll_s=0)


def test_failed_smoke_test_restores_previous_config():
    sm = FakeSM(existing="old-config")
    with pytest.raises(deploy.DeployError, match="restored previous config"):
        deploy.deploy("arn:pkg", "ep", "arn:role", CFG, [], sm, FakeRuntime(good=False), GOLDEN, poll_s=0)
    last = [c for c in sm.calls if c[0] == "update_endpoint"][-1][1]
    assert last["EndpointConfigName"] == "old-config" and "DeploymentConfig" not in last


def test_sagemaker_pipeline_definition_builds(monkeypatch):
    pytest.importorskip("sagemaker")
    import boto3
    from sagemaker.processing import ScriptProcessor
    from sagemaker.workflow.pipeline_context import PipelineSession
    from driftguard_mlops.sagemaker_pipeline import build_pipeline
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x"); monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "y")
    monkeypatch.setattr(ScriptProcessor, "_upload_code", lambda self, code, kms_key=None: "s3://bkt/code/sm_entry.py", raising=False)
    with mock.patch("sagemaker.s3.S3Uploader.upload", return_value="s3://bkt/code/sm_entry.py"):
        sess = PipelineSession(boto_session=boto3.Session(region_name="us-east-1"), default_bucket="bkt")
        pl = build_pipeline(sess, "arn:aws:iam::123456789012:role/r", "123.dkr.ecr.us-east-1.amazonaws.com/mlops:1", "123.dkr.ecr.us-east-1.amazonaws.com/mlops:1",
                            "123.dkr.ecr.us-east-1.amazonaws.com/serving:1", "bkt")
        d = json.loads(pl.definition())
    names = [s["Name"] for s in d["Steps"]]
    assert names == ["ValidateData", "SplitData", "Train", "Evaluate", "PassedGates?"]
    cond = d["Steps"][-1]["Arguments"]
    assert cond["IfSteps"][0]["Name"] == "RegisterModel" and cond["ElseSteps"][0]["Type"] == "Fail"
    assert {p["Name"] for p in d["Parameters"]} >= {"DataS3Uri", "BaseModelId", "Epochs", "LearningRate", "TrainInstanceType", "GitSha"}
    assert "gate.passed_int" in json.dumps(cond["Conditions"])
