from fastapi.testclient import TestClient

from main import create_app

from conftest import CSV, make_zip


def _post(client, dtype="tabular", ref=None, prod=None, ref_name="r.zip", prod_name="p.zip"):
    ref = ref if ref is not None else make_zip({"d.csv": CSV})
    prod = prod if prod is not None else make_zip({"d.csv": CSV})
    return client.post("/api/jobs", data={"dataset_type": dtype},
                       files={"reference": (ref_name, ref, "application/zip"), "production": (prod_name, prod, "application/zip")})


def test_health_and_types():
    c = TestClient(create_app())
    h = c.get("/api/health").json()
    assert h["status"] == "ok" and h["mock_enabled"] is False
    assert h["llm_script"] is False and all(h["drift_scripts"].values())
    assert len(c.get("/api/dataset-types").json()) == 5


def test_bad_inputs():
    c = TestClient(create_app())
    assert _post(c, dtype="nope").status_code == 400
    zipfile_bytes = make_zip({"d.csv": CSV})
    r = c.post("/api/jobs", data={"dataset_type": "tabular"}, files=[
        ("reference", ("r.zip", zipfile_bytes, "application/zip")), ("reference", ("x.csv", CSV, "text/csv")),
        ("production", ("p.csv", CSV, "text/csv"))])
    assert r.status_code == 400 and r.json()["detail"]["code"] == "mixed_upload"
    assert c.get("/api/jobs/missing").status_code == 404


def test_missing_drift_script_gives_clear_error(monkeypatch):
    from services import drift_service
    monkeypatch.setitem(drift_service.DRIFT_MODULES, "tabular", "models.drift_models.tabular_drift_nope")
    c = TestClient(create_app())
    jid = _post(c).json()["job_id"]
    job = c.get(f"/api/jobs/{jid}").json()
    assert job["status"] == "failed"
    assert job["error"]["code"] == "drift_script_missing"
    assert "tabular_drift_nope.py" in job["error"]["message"]
    assert job["validation"]["success"] is True


def test_validation_failure():
    c = TestClient(create_app())
    jid = _post(c, ref=make_zip({"x.bin": "zzz"})).json()["job_id"]
    job = c.get(f"/api/jobs/{jid}").json()
    assert job["status"] == "failed" and job["error"]["code"] == "validation_failed"


def test_not_a_zip_content():
    c = TestClient(create_app())
    jid = _post(c, ref=b"not a zip").json()["job_id"]
    job = c.get(f"/api/jobs/{jid}").json()
    assert job["error"]["code"] == "invalid_zip"


def test_upload_limit(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0")
    c = TestClient(create_app())
    assert _post(c).status_code == 413


def test_plain_files_accepted_and_relevance_hint():
    c = TestClient(create_app())
    # plain image files with the wrong type selected -> clear hint
    from PIL import Image
    import io
    buf = io.BytesIO(); Image.new("RGB", (4, 4)).save(buf, "PNG")
    files = [("reference", (f"{i}.png", buf.getvalue(), "image/png")) for i in range(3)] + [("production", ("a.png", buf.getvalue(), "image/png"))]
    jid = c.post("/api/jobs", data={"dataset_type": "tabular"}, files=files).json()["job_id"]
    job = c.get(f"/api/jobs/{jid}").json()
    assert job["status"] == "failed" and job["error"]["code"] == "validation_failed"
    assert any("look like Computer Vision" in d for d in job["error"]["details"])
    assert job["files"]["reference"]["name"] == "0.png (+2 more)"


def test_single_csv_file_upload_reaches_drift_stage(monkeypatch):
    from services import drift_service
    monkeypatch.setitem(drift_service.DRIFT_MODULES, "tabular", "models.drift_models.tabular_drift_nope")
    c = TestClient(create_app())
    files = [("reference", ("r.csv", CSV, "text/csv")), ("production", ("p.csv", CSV, "text/csv"))]
    jid = c.post("/api/jobs", data={"dataset_type": "tabular"}, files=files).json()["job_id"]
    job = c.get(f"/api/jobs/{jid}").json()
    assert job["validation"]["success"] is True and job["error"]["code"] == "drift_script_missing"


def test_mock_mode_full_flow(monkeypatch):
    from services import drift_service
    monkeypatch.setitem(drift_service.DRIFT_MODULES, "tabular", "models.drift_models.tabular_drift_nope")
    monkeypatch.setenv("ENABLE_MOCK_RESULTS", "true")
    c = TestClient(create_app())
    jid = _post(c).json()["job_id"]
    job = c.get(f"/api/jobs/{jid}").json()
    assert job["status"] == "completed" and job["progress"] == 100
    rep = c.get(f"/api/jobs/{jid}/report").json()
    assert rep["drift"]["features"] and rep["llm"]["status"] == "ok"
    assert any("MOCK" in w for w in rep["warnings"])
