"""Job orchestration: extract -> validate -> drift -> plots -> LLM -> report."""
import copy
import logging
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from config import get_settings
from services.drift_service import IntegrationError, publish_plots, run_drift
from services import feedback_service, telemetry, upload_store
from services.llm_service import build_llm_input, run_llm
from services.validation_service import check_compatibility, validate_dataset
from services.zip_service import ZipError, cleanup, safe_extract

log = logging.getLogger("drift.pipeline")

STAGES = [
    ("extract", "Extract archives"),
    ("validate", "Validate datasets"),
    ("drift", "Run drift detection"),
    ("plots", "Prepare visualizations"),
    ("llm", "Interpret results"),
    ("report", "Build report"),
]
_JOBS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()


class StageError(Exception):
    def __init__(self, stage: str, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.stage, self.code, self.message, self.details = stage, code, message, details


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_job(dataset_type: str, files: Dict[str, Any]) -> str:
    _purge_old()
    job_id = uuid.uuid4().hex[:12]
    job = {
        "job_id": job_id, "status": "queued", "progress": 0, "stage": None,
        "stages": [{"key": k, "label": l, "status": "pending", "message": ""} for k, l in STAGES],
        "dataset_type": dataset_type, "files": files, "validation": None,
        "error": None, "report": None, "created_at": _now(), "_ts": time.time(),
    }
    with _LOCK:
        _JOBS[job_id] = job
    return job_id


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        snap = copy.deepcopy(job)
    for k in [k for k in snap if k.startswith("_")]:
        snap.pop(k)
    return snap


def get_llm_input(job_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        job = _JOBS.get(job_id)
        return copy.deepcopy(job.get("_llm_input")) if job else None


def _purge_old() -> None:
    s = get_settings()
    cutoff = time.time() - s.job_ttl_minutes * 60
    with _LOCK:
        old = [j for j, v in _JOBS.items() if v["_ts"] < cutoff]
        for j in old:
            _JOBS.pop(j, None)
    for j in old:
        shutil.rmtree(s.generated_dir / j, ignore_errors=True)


def _stage(job_id: str, key: str, status: str, message: str = "") -> None:
    with _LOCK:
        job = _JOBS[job_id]
        job["status"] = "running"
        for st in job["stages"]:
            if st["key"] == key:
                st["status"], st["message"] = status, message
        job["stage"] = key
        done = sum(1 for st in job["stages"] if st["status"] in ("done", "skipped"))
        job["progress"] = int(done / len(job["stages"]) * 100)


def _set(job_id: str, **kw) -> None:
    with _LOCK:
        _JOBS[job_id].update(kw)


def _store_inputs(job_id: str, dataset_type: str, sources: Dict[str, str], s) -> None:
    with _LOCK:
        meta = copy.deepcopy(_JOBS.get(job_id, {}).get("files", {}))
    res = upload_store.store_job_inputs(job_id, dataset_type, sources, meta, s)
    telemetry.emit("inputs_stored", job_id=job_id, dataset_type=dataset_type, **{k: v for k, v in res.items() if k != "location"})


def run_job(job_id: str, dataset_type: str, workdir: str, sources: Dict[str, str]) -> None:
    s = get_settings()
    work = Path(workdir)
    started = time.time()
    # Copy the original uploads to S3 in parallel with the analysis; joined before the temp folder is deleted.
    uploader = None
    if upload_store.enabled(s):
        uploader = threading.Thread(target=_store_inputs, args=(job_id, dataset_type, sources, s), daemon=True, name=f"store-{job_id}")
        uploader.start()
    try:
        # 1. extract
        _stage(job_id, "extract", "running")
        dirs = {}
        for name in ("reference", "production"):
            src = Path(sources[name])
            try:
                # a directory means the user uploaded plain files (no ZIP)
                dirs[name] = src if src.is_dir() else safe_extract(src, work / f"{name}_data", s)
            except ZipError as e:
                raise StageError("extract", e.code, f"{name.capitalize()} ZIP: {e.message}")
        _stage(job_id, "extract", "done")

        # 2. validate
        _stage(job_id, "validate", "running")
        validation = {n: validate_dataset(dataset_type, d) for n, d in dirs.items()}
        validation["compatibility"] = check_compatibility(dataset_type, validation["reference"], validation["production"])
        validation["success"] = validation["reference"]["success"] and validation["production"]["success"] and validation["compatibility"]["compatible"]
        _set(job_id, validation=validation)
        if not validation["success"]:
            errs = [f"Reference: {e}" for e in validation["reference"]["errors"]] + \
                   [f"Production: {e}" for e in validation["production"]["errors"]] + validation["compatibility"]["errors"]
            raise StageError("validate", "validation_failed", "Dataset validation failed", errs)
        _stage(job_id, "validate", "done")

        # 3. drift
        _stage(job_id, "drift", "running")
        try:
            drift = run_drift(dataset_type, str(dirs["reference"]), str(dirs["production"]), s)
        except IntegrationError as e:
            raise StageError("drift", e.code, e.message, e.details)
        _stage(job_id, "drift", "done")

        # 4. plots (publish image files so the browser can load them)
        _stage(job_id, "plots", "running")
        drift["plots"] = publish_plots(drift.get("plots", []), job_id, s)
        _stage(job_id, "plots", "done")

        # 5. LLM (failure here never fails the job)
        _stage(job_id, "llm", "running")
        llm_input = build_llm_input(dataset_type, validation, drift, s)
        _set(job_id, _llm_input=llm_input)
        llm = run_llm(llm_input, s)
        if s.collect_training_data and llm["status"] == "ok" and llm.get("source") != "rule_based":   # never train on rule output
            try:
                feedback_service.store("interpretations", {"job_id": job_id, "dataset_type": dataset_type, "llm_input": llm_input,
                                                           "interpretation": llm["interpretation"], "app_version": s.app_version}, s)
            except Exception:
                log.warning("could not store interpretation record", exc_info=True)
        if llm["status"] == "ok" and llm.get("source") == "rule_based":
            _stage(job_id, "llm", "done", "Rule-based summary used (AI interpreter unavailable)")
        elif llm["status"] == "ok":
            _stage(job_id, "llm", "done")
        else:
            _stage(job_id, "llm", "skipped", llm["message"])

        # 6. report
        _stage(job_id, "report", "running")
        report = build_report(job_id, dataset_type, get_job(job_id)["files"], validation, drift, llm)
        _stage(job_id, "report", "done")
        _set(job_id, report=report, status="completed", progress=100)
        o = drift.get("overall", {})
        telemetry.emit("job_completed", job_id=job_id, dataset_type=dataset_type, duration_s=round(time.time() - started, 2),
                       drift_detected=o.get("drift_detected"), severity=o.get("severity"), score=o.get("score"),
                       n_features=len(drift.get("features", [])), llm_status=llm["status"], app_version=s.app_version)
    except StageError as e:
        _fail(job_id, e.stage, e.code, e.message, e.details)
    except Exception as e:  # unexpected
        log.exception("Job %s crashed", job_id)
        cur = get_job(job_id).get("stage") or "unknown"
        _fail(job_id, cur, "unexpected_error", f"{type(e).__name__}: {e}")
    finally:
        if uploader is not None:
            uploader.join(timeout=900)
        cleanup(work)


def _fail(job_id: str, stage: str, code: str, message: str, details: Any = None) -> None:
    with _LOCK:
        job = _JOBS[job_id]
        for st in job["stages"]:
            if st["key"] == stage:
                st["status"], st["message"] = "failed", message
        job["status"] = "failed"
        job["error"] = {"stage": stage, "code": code, "message": message, "details": details}
    telemetry.emit("job_failed", job_id=job_id, stage=stage, code=code, dataset_type=_JOBS[job_id]["dataset_type"])


def build_report(job_id, dataset_type, files, validation, drift, llm) -> Dict[str, Any]:
    warnings = []
    for n in ("reference", "production"):
        warnings += [f"{n.capitalize()}: {w}" for w in validation[n]["warnings"]]
    warnings += validation["compatibility"]["warnings"]
    warnings += drift.get("warnings", [])
    limitations = []
    if llm["status"] == "ok":
        if llm.get("source") == "rule_based":
            warnings.append(f"LLM interpretation not used: {llm['message']}")
        limitations += llm["interpretation"].get("limitations", [])
    else:
        warnings.append(f"LLM interpretation not available: {llm['message']}")
        limitations.append("No LLM interpretation is included. Findings above are numerical results only.")
    return {
        "job_id": job_id,
        "generated_at": _now(),
        "dataset_type": dataset_type,
        "datasets": {n: {"file": files.get(n, {}), "validation": validation[n]} for n in ("reference", "production")},
        "compatibility": validation["compatibility"],
        "drift": drift,
        "llm": llm,
        "warnings": warnings,
        "limitations": limitations,
    }
