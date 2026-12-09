import json
from unittest import mock

from fastapi.testclient import TestClient

from main import create_app
from services import drift_service

from conftest import CSV, make_zip


def _mock_job(monkeypatch, tmp_path, collect=False):
    monkeypatch.setitem(drift_service.DRIFT_MODULES, "tabular", "models.drift_models.tabular_drift_nope")
    monkeypatch.setenv("ENABLE_MOCK_RESULTS", "true")
    monkeypatch.setenv("FEEDBACK_DIR", str(tmp_path / "fb"))
    monkeypatch.setenv("COLLECT_TRAINING_DATA", "true" if collect else "false")
    c = TestClient(create_app())
    files = {"reference": ("r.zip", make_zip({"d.csv": CSV}), "application/zip"), "production": ("p.zip", make_zip({"d.csv": CSV}), "application/zip")}
    return c, c.post("/api/jobs", data={"dataset_type": "tabular"}, files=files).json()["job_id"]


def test_feedback_is_stored_and_event_emitted(monkeypatch, tmp_path, capsys):
    c, jid = _mock_job(monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert "DG_EVENT" in out and '"event": "job_completed"' in out
    r = c.post(f"/api/jobs/{jid}/feedback", json={"rating": "down", "comment": "too vague"})
    assert r.status_code == 201
    files = list((tmp_path / "fb" / "feedback").rglob("*.json"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text())
    assert rec["rating"] == "down" and rec["job_id"] == jid and "llm_input" not in rec


def test_collect_flag_stores_interpretation_and_input(monkeypatch, tmp_path):
    c, jid = _mock_job(monkeypatch, tmp_path, collect=True)
    assert len(list((tmp_path / "fb" / "interpretations").rglob("*.json"))) == 1
    c.post(f"/api/jobs/{jid}/feedback", json={"rating": "up"})
    rec = json.loads(next((tmp_path / "fb" / "feedback").rglob("*.json")).read_text())
    assert rec["llm_input"]["dataset_type"] == "tabular"


def test_feedback_validation(monkeypatch, tmp_path):
    c, jid = _mock_job(monkeypatch, tmp_path)
    assert c.post(f"/api/jobs/{jid}/feedback", json={"rating": "meh"}).status_code == 422
    assert c.post("/api/jobs/nope/feedback", json={"rating": "up"}).status_code == 404
    bad = c.post(f"/api/jobs/{jid}/feedback", json={"rating": "down", "corrected_interpretation": {"x": 1}})
    assert bad.status_code == 422
    good = {"overall_conclusion": "c", "drift_assessment": {"drift_detected": True, "severity": "high", "confidence": "high"}}
    assert c.post(f"/api/jobs/{jid}/feedback", json={"rating": "down", "corrected_interpretation": good}).status_code == 201


def test_failed_job_emits_event(capsys, monkeypatch):
    monkeypatch.setitem(drift_service.DRIFT_MODULES, "tabular", "models.drift_models.tabular_drift_nope")
    c = TestClient(create_app())
    files = {"reference": ("r.zip", make_zip({"d.csv": CSV}), "application/zip"), "production": ("p.zip", make_zip({"d.csv": CSV}), "application/zip")}
    c.post("/api/jobs", data={"dataset_type": "tabular"}, files=files)
    assert '"event": "job_failed"' in capsys.readouterr().out


def test_s3_store_uses_sse(monkeypatch, tmp_path):
    from config import Settings
    from services import feedback_service
    monkeypatch.setenv("FEEDBACK_S3_URI", "s3://bkt/pre")
    fake = mock.MagicMock()
    with mock.patch.dict("sys.modules", {"boto3": mock.MagicMock(client=lambda *_: fake)}):
        loc = feedback_service.store("feedback", {"a": 1}, Settings())
    kw = fake.put_object.call_args.kwargs
    assert kw["Bucket"] == "bkt" and kw["Key"].startswith("pre/feedback/") and kw["ServerSideEncryption"] == "AES256" and loc.startswith("s3://bkt/pre/")


def test_remote_client(monkeypatch):
    import pytest
    from models.llms import remote_client
    monkeypatch.delenv("INTERPRETER_ENDPOINT_NAME", raising=False); monkeypatch.delenv("INTERPRETER_URL", raising=False)
    with pytest.raises(RuntimeError, match="No remote interpreter"):
        remote_client.invoke_remote({})
    monkeypatch.setenv("INTERPRETER_ENDPOINT_NAME", "ep")
    fake = mock.MagicMock(); fake.invoke_endpoint.return_value = {"Body": mock.MagicMock(read=lambda: b'{"overall_conclusion":"x"}')}
    with mock.patch.dict("sys.modules", {"boto3": mock.MagicMock(client=lambda *_a, **_k: fake)}):
        assert remote_client.invoke_remote({"a": 1})["overall_conclusion"] == "x"
        fake.invoke_endpoint.side_effect = Exception("boom")
        with pytest.raises(RuntimeError, match="call failed"):
            remote_client.invoke_remote({})
