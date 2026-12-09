import json

from driftguard_mlops import local_pipeline, make_sample_data
from driftguard_mlops.cli import main as cli
from driftguard_mlops.config import load_config
from driftguard_mlops.registry import LocalRegistry, SageMakerRegistry
from driftguard_mlops.splits import write_jsonl

CFG = load_config()


def data(tmp_path, n=500):
    p = tmp_path / "data.jsonl"
    write_jsonl(str(p), make_sample_data.make_records(n))
    return str(p)


def test_local_pipeline_registers_a_passing_model(tmp_path):
    r = local_pipeline.run(data(tmp_path), str(tmp_path / "w"), CFG)
    assert r["status"] == "registered" and r["registered"] == "0001"
    reg = LocalRegistry(str(tmp_path / "w" / "registry"), CFG["model_package_group"])
    assert reg.get("0001")["status"] == "PendingManualApproval" and reg.champion() is None


def test_local_pipeline_stops_on_bad_data(tmp_path):
    r = local_pipeline.run(data(tmp_path, n=100), str(tmp_path / "w"), CFG)
    assert r["status"] == "failed_data_validation" and r["registered"] is None and "min_records" in r["stages"]["validate_data"]["failed"]


def test_second_run_is_compared_to_champion(tmp_path):
    root = str(tmp_path / "reg")
    d = data(tmp_path)
    r1 = local_pipeline.run(d, str(tmp_path / "w1"), CFG, registry_root=root)
    LocalRegistry(root, CFG["model_package_group"]).set_status(r1["registered"], "Approved")
    ev = json.loads((tmp_path / "w1" / "evaluation" / "evaluation.json").read_text())
    r2 = local_pipeline.run(d, str(tmp_path / "w2"), CFG, registry_root=root)
    ev2 = json.loads((tmp_path / "w2" / "evaluation" / "evaluation.json").read_text())
    assert ev["champion_metrics"] is None and ev2["champion_metrics"]["severity_match_rate"] == ev["metrics"]["severity_match_rate"] and ev2["gate"]["champion_compared"]
    assert r2["registered"] == "0002"


def test_cli_steps_chain(tmp_path):
    d = data(tmp_path)
    w = str(tmp_path / "w")
    assert cli(["validate-data", "--data", d, "--out-dir", w + "/v"]) == 0
    assert cli(["split", "--data", d, "--out-dir", w + "/s"]) == 0
    assert cli(["train", "--train", w + "/s/train.jsonl", "--validation", w + "/s/validation.jsonl", "--model-dir", w + "/m", "--dry-run"]) == 0
    assert (tmp_path / "w" / "m" / "training_plan.json").exists()
    assert cli(["eval-model", "--test", w + "/s/test.jsonl", "--out-dir", w + "/e"]) == 0
    assert cli(["register", "--evaluation", w + "/e/evaluation.json", "--model-uri", "baseline", "--registry-root", w + "/r"]) == 0
    assert cli(["validate-data", "--data", data(tmp_path, 50), "--out-dir", w + "/v2"]) == 2          # failing data exits non-zero


def test_register_refuses_failed_gate(tmp_path):
    ev = tmp_path / "e.json"
    ev.write_text(json.dumps({"metrics": {}, "gate": {"passed": False}}))
    assert cli(["register", "--evaluation", str(ev), "--model-uri", "x", "--registry-root", str(tmp_path / "r")]) == 3


class FakeSM:
    def __init__(self): self.calls = []
    def describe_model_package_group(self, **kw): raise Exception("nope")
    def create_model_package_group(self, **kw): self.calls.append(("group", kw))
    def create_model_package(self, **kw): self.calls.append(("pkg", kw)); return {"ModelPackageArn": "arn:pkg/1"}
    def update_model_package(self, **kw): self.calls.append(("upd", kw))
    def list_model_packages(self, **kw): self.calls.append(("list", kw)); return {"ModelPackageSummaryList": []}


def test_sagemaker_registry_calls():
    fake = FakeSM()
    reg = SageMakerRegistry("grp", client=fake)
    reg.ensure_group()
    arn = reg.register("s3://b/model.tar.gz", {"severity_match_rate": 0.97}, {"passed": True}, {"base_model_id": "m", "epochs": 3}, {"git_sha": "abc"},
                       inference_image="123.dkr.ecr/x:1", metrics_s3_uri="s3://b/metrics.json")
    kw = dict(fake.calls)["pkg"]
    assert arn == "arn:pkg/1" and kw["ModelApprovalStatus"] == "PendingManualApproval"
    assert kw["InferenceSpecification"]["Containers"][0]["ModelDataUrl"] == "s3://b/model.tar.gz"
    assert kw["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"] == "s3://b/metrics.json" and kw["CustomerMetadataProperties"]["git_sha"] == "abc"
    reg.set_status(arn, "Approved", "ok")
    assert dict(fake.calls)["upd"]["ModelApprovalStatus"] == "Approved"
    assert reg.champion() is None and reg.champion_metrics() is None
