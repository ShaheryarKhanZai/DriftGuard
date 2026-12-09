"""End-to-end through the API with the REAL drift models (offline 'light' encoders). Skipped if torch/matplotlib are missing."""
import io
import wave

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")
from fastapi.testclient import TestClient  # noqa: E402

from conftest import make_zip  # noqa: E402
from main import create_app  # noqa: E402

rng = np.random.default_rng(0)


def _tab(shift):
    n = 800
    import pandas as pd
    df = pd.DataFrame({"age": rng.normal(40 + shift * 8, 10, n).round(), "income": rng.lognormal(10 + shift * .4, .5, n).round(),
                       "region": rng.choice(["N", "S", "E", "W"], n), "tenure": rng.exponential(5, n)})
    return {"data.csv": df.to_csv(index=False)}


def _ts(shift):
    import pandas as pd
    x = np.arange(2000)
    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=2000, freq="h"),
                       "temp": 20 + 3 * np.sin(x / 24 * 2 * np.pi) + rng.normal(0, 1, 2000) + shift * x / 300})
    return {"s.csv": df.to_csv(index=False)}


def _txt(shift):
    import pandas as pd
    w = "the service product order delivery late refund great quality price support".split()
    docs = [" ".join(rng.choice(w, rng.integers(8, 20) + shift * 30)) for _ in range(250)]
    return {"docs.csv": pd.DataFrame({"text": docs}).to_csv(index=False)}


def _img(shift):
    from PIL import Image
    out = {}
    for i in range(100):
        b = io.BytesIO()
        Image.fromarray(rng.normal(110 + shift * 60, 30, (40, 40, 3)).clip(0, 255).astype("uint8")).save(b, "PNG")
        out[f"{i}.png"] = b.getvalue()
    return out


def _aud(shift):
    out = {}
    for i in range(40):
        t = np.arange(16000) / 16000
        y = (0.3 * np.sin(2 * np.pi * (300 + shift * 400) * t) + rng.normal(0, .05 + shift * .1, len(t))).clip(-1, 1)
        b = io.BytesIO()
        with wave.open(b, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes((y * 32767).astype("<i2").tobytes())
        out[f"{i}.wav"] = b.getvalue()
    return out


@pytest.mark.parametrize("dtype,gen", [("tabular", _tab), ("timeseries", _ts), ("text", _txt), ("vision", _img), ("audio", _aud)])
def test_real_model_end_to_end(dtype, gen, monkeypatch, tmp_path):
    monkeypatch.setenv("DRIFT_ENCODER", "light")
    monkeypatch.setenv("DRIFT_WORK_DIR", str(tmp_path / "work"))
    import models.drift_models._drift_core as core
    monkeypatch.setattr(core, "OFFLINE_STUB_ENCODERS", True, raising=False)
    c = TestClient(create_app())
    files = {"reference": ("r.zip", make_zip(gen(0)), "application/zip"), "production": ("p.zip", make_zip(gen(1)), "application/zip")}
    jid = c.post("/api/jobs", data={"dataset_type": dtype}, files=files).json()["job_id"]
    job = c.get(f"/api/jobs/{jid}").json()
    assert job["status"] == "completed", job["error"]
    d = job["report"]["drift"]
    assert d["overall"]["severity"] and d["features"] and d["charts"]
    assert all(p.get("url") for p in d["plots"])
    assert any(p.get("spec") and p["spec"]["panels"] for p in d["plots"]), "interactive chart specs missing"
    assert (tmp_path / "generated" / jid).exists()
