"""Uploaded inputs are copied to S3 without ever breaking the job."""
import json
import time

from fastapi.testclient import TestClient

from config import get_settings
from conftest import CSV, make_zip
from main import create_app
from services import upload_store


class FakeS3:
    def __init__(self, fail=False):
        self.uploaded, self.objects, self.fail = [], {}, fail

    def upload_file(self, path, bucket, key, ExtraArgs=None):
        if self.fail:
            raise RuntimeError("AccessDenied")
        self.uploaded.append((bucket, key, open(path, "rb").read(), ExtraArgs))

    def put_object(self, Bucket, Key, Body, **kw):
        self.objects[Key] = json.loads(Body)


def _settings(monkeypatch, uri="s3://bkt/uploads"):
    monkeypatch.setenv("UPLOADS_S3_URI", uri)
    return get_settings()


def test_disabled_by_default():
    assert upload_store.store_job_inputs("j", "tabular", {}, {}, get_settings()) == {"status": "disabled"}


def test_zip_and_plain_files_are_stored_with_manifest(monkeypatch, tmp_path):
    s = _settings(monkeypatch)
    ref = tmp_path / "reference.zip"; ref.write_bytes(make_zip({"a.csv": CSV}))
    prod = tmp_path / "prod_files"; prod.mkdir()
    (prod / "p1.csv").write_text(CSV); (prod / "p2.csv").write_text(CSV)
    s3 = FakeS3()
    res = upload_store.store_job_inputs("job1", "tabular", {"reference": str(ref), "production": str(prod)},
                                        {"reference": {"name": "my data (v2).zip"}, "production": {}}, s, s3)
    assert res["status"] == "stored" and res["n_files"] == 3
    keys = [k for _, k, _, _ in s3.uploaded]
    assert all(k.startswith("uploads/tabular/") and "/job1/" in k for k in keys)
    assert any(k.endswith("/reference/my_data__v2_.zip") for k in keys)
    assert sum("/production/" in k for k in keys) == 2
    assert all(x[3] == {"ServerSideEncryption": "AES256"} for x in s3.uploaded)
    man = next(v for k, v in s3.objects.items() if k.endswith("/job1/manifest.json"))
    assert man["job_id"] == "job1" and len(man["files"]) == 3 and all(len(f["sha256"]) == 64 for f in man["files"])


def test_storage_failure_is_reported_not_raised(monkeypatch, tmp_path):
    s = _settings(monkeypatch)
    f = tmp_path / "r.zip"; f.write_bytes(b"x")
    res = upload_store.store_job_inputs("j", "text", {"reference": str(f), "production": str(f)}, {}, s, FakeS3(fail=True))
    assert res["status"] == "failed" and "AccessDenied" in res["error"]


def _mock_drift(monkeypatch):
    from services import drift_service
    monkeypatch.setitem(drift_service.DRIFT_MODULES, "tabular", "models.drift_models.tabular_drift_nope")
    monkeypatch.setenv("ENABLE_MOCK_RESULTS", "true")


def _run_job(client):
    r = client.post("/api/jobs", data={"dataset_type": "tabular"},
                    files=[("reference", ("r.zip", make_zip({"d.csv": CSV}))), ("production", ("p.zip", make_zip({"d.csv": CSV})))])
    assert r.status_code == 202
    jid = r.json()["job_id"]
    for _ in range(100):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("completed", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_job_copies_inputs_before_temp_files_are_deleted(monkeypatch):
    _settings(monkeypatch)
    _mock_drift(monkeypatch)
    seen = {}
    def fake_store(job_id, dataset_type, sources, meta, settings, s3=None):
        from pathlib import Path
        seen.update(job_id=job_id, files=sorted(Path(p).name for p in sources.values()), existed=all(Path(p).exists() for p in sources.values()))
        return {"status": "stored", "n_files": 2}
    monkeypatch.setattr(upload_store, "store_job_inputs", fake_store)
    job = _run_job(TestClient(create_app()))
    assert job["status"] == "completed"
    assert seen["existed"] and seen["files"] == ["production.zip", "reference.zip"]


def test_s3_outage_does_not_fail_the_job(monkeypatch):
    _settings(monkeypatch)
    _mock_drift(monkeypatch)
    monkeypatch.setattr(upload_store, "store_job_inputs", lambda *a, **k: {"status": "failed", "error": "x"})
    assert _run_job(TestClient(create_app()))["status"] == "completed"
