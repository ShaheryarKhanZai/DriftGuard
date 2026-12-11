"""SageMaker-compatible inference server for the interpreter (GET /ping, POST /invocations on port 8080).

Loads base model + LoRA adapter from /opt/ml/model with the prompt settings it was trained with (runtime.py). Never returns an interpretation that fails the output contract
or contradicts the numeric input; it returns an error instead and the app shows that error.
"""
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from driftguard_mlops.contracts import InterpreterInput, InterpreterOutput, norm_sev
from driftguard_mlops.prompting import extract_json

MODEL_DIR = os.getenv("MODEL_DIR", "/opt/ml/model")
ENFORCE = os.getenv("ENFORCE_CONSISTENCY", "true").lower() == "true"
STATE = {"model": None, "tok": None, "error": None}


def _load():
    try:
        from driftguard_mlops.predict import load_hf
        STATE["model"], STATE["tok"] = load_hf(MODEL_DIR)
    except Exception as e:  # reported through /ping
        STATE["error"] = f"{type(e).__name__}: {e}"


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load, daemon=True).start()
    yield


app = FastAPI(title="DriftGuard interpreter", lifespan=lifespan)
LOCK = threading.Lock()   # one generation at a time on a single GPU


@app.get("/ping")
def ping():
    if STATE["error"]:
        return JSONResponse({"error": STATE["error"]}, status_code=500)
    return JSONResponse({"status": "ready" if STATE["model"] else "loading"}, status_code=200 if STATE["model"] else 503)


@app.post("/invocations")
def invocations(payload: dict):
    if not STATE["model"]:
        raise HTTPException(503, "model not loaded")
    try:
        inp = InterpreterInput.model_validate(payload)
    except Exception as e:
        raise HTTPException(422, f"invalid input: {str(e)[:200]}")
    from driftguard_mlops.predict import generate_one
    from driftguard_mlops.runtime import UnsupportedModality, check_modality
    try:
        check_modality(STATE["tok"].dg_meta, inp.dataset_type)
    except UnsupportedModality as e:
        raise HTTPException(422, str(e))
    t0 = time.time()
    with LOCK:
        raw = generate_one(STATE["model"], STATE["tok"], payload)
    parsed = extract_json(raw)
    if parsed is None:
        raise HTTPException(502, "model did not return JSON (the answer may have been cut off)")
    try:
        out = InterpreterOutput.model_validate(parsed)
    except Exception:
        raise HTTPException(502, "model output violates the output contract")
    if ENFORCE and norm_sev(out.drift_assessment.severity) != norm_sev(inp.overall.get("severity")):
        raise HTTPException(502, "model output contradicts the input severity")
    return JSONResponse(out.model_dump(), headers={"X-Latency-S": f"{time.time() - t0:.2f}"})
