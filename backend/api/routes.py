import importlib.util
import os
import re
import tempfile
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field, ValidationError
from schemas.schemas import LLMInterpretation
from typing import Optional
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from config import get_settings
from schemas.schemas import DatasetType, JobCreated, JobStatus
from services import feedback_service, pipeline, telemetry
from services.drift_service import DRIFT_MODULES
from services.llm_service import LLM_MODULE
from services.validation_service import DATASET_TYPES, TYPE_IDS
from services.zip_service import UploadTooLarge, save_upload

router = APIRouter()
MAX_FILES_PER_ROLE = 5000


def _available(modname: str) -> bool:
    try:
        return importlib.util.find_spec(modname) is not None
    except (ImportError, ValueError):
        return False


def _safe_name(name: str, used: set) -> str:
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", os.path.basename((name or "file").replace("\\", "/"))) or "file"
    if base.startswith("."):
        base = "_" + base
    stem, dot, ext = base.rpartition(".")
    cand, i = base, 1
    while cand.lower() in used:
        cand = f"{stem or base}_{i}{dot}{ext}" if dot else f"{base}_{i}"
        i += 1
    used.add(cand.lower())
    return cand


@router.get("/health")
def health():
    s = get_settings()
    return {
        "status": "ok",
        "version": s.app_version,
        "mock_enabled": s.enable_mock_results,
        "limits": {"max_upload_mb": s.max_upload_mb, "max_extracted_mb": s.max_extracted_mb},
        "drift_scripts": {t: _available(m) for t, m in DRIFT_MODULES.items()},
        "llm_script": _available(LLM_MODULE),
    }


@router.get("/dataset-types", response_model=list[DatasetType])
def dataset_types():
    return DATASET_TYPES


async def _save_role(role: str, uploads: List[UploadFile], work: Path, budget: int):
    """One ZIP -> stored as a zip. Otherwise plain files -> stored in a folder. Returns (source_path, meta, bytes_used)."""
    if not uploads:
        raise HTTPException(400, detail={"code": "invalid_file", "message": f"No {role} file was uploaded"})
    if len(uploads) > MAX_FILES_PER_ROLE:
        raise HTTPException(400, detail={"code": "too_many_files", "message": f"Too many {role} files (limit {MAX_FILES_PER_ROLE})"})
    names = [u.filename or "" for u in uploads]
    zips = [n for n in names if n.lower().endswith(".zip")]
    if zips and len(uploads) > 1:
        raise HTTPException(400, detail={"code": "mixed_upload", "message": f"For {role}, upload either one ZIP or individual files, not both"})
    if zips:
        dest = work / f"{role}.zip"
        size = await save_upload(uploads[0], dest, budget)
        return dest, {"name": names[0], "size_bytes": size, "kind": "zip"}, size
    folder = work / f"{role}_files"
    folder.mkdir()
    used, total = set(), 0
    for up in uploads:
        size = await save_upload(up, folder / _safe_name(up.filename, used), budget - total)
        total += size
    label = names[0] if len(names) == 1 else f"{names[0]} (+{len(names) - 1} more)"
    return folder, {"name": label, "size_bytes": total, "kind": "files", "n_files": len(names)}, total


@router.post("/jobs", response_model=JobCreated, status_code=202)
async def create_job(
    background: BackgroundTasks,
    dataset_type: str = Form(...),
    reference: List[UploadFile] = File(...),
    production: List[UploadFile] = File(...),
):
    s = get_settings()
    if dataset_type not in TYPE_IDS:
        raise HTTPException(400, detail={"code": "invalid_dataset_type", "message": f"dataset_type must be one of {TYPE_IDS}"})

    work = Path(tempfile.mkdtemp(prefix="drift_", dir=s.temp_root))
    try:
        sources, meta = {}, {}
        for role, ups in (("reference", reference), ("production", production)):
            sources[role], meta[role], _ = await _save_role(role, ups, work, s.max_upload_bytes)
    except UploadTooLarge as e:
        pipeline.cleanup(work)
        raise HTTPException(413, detail={"code": "upload_too_large", "message": str(e)})
    except Exception:
        pipeline.cleanup(work)
        raise

    job_id = pipeline.create_job(dataset_type, meta)
    background.add_task(pipeline.run_job, job_id, dataset_type, str(work), {k: str(v) for k, v in sources.items()})
    return {"job_id": job_id}


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str):
    job = pipeline.get_job(job_id)
    if job is None:
        raise HTTPException(404, detail={"code": "job_not_found", "message": "Job not found or expired"})
    return job


@router.get("/jobs/{job_id}/report")
def get_report(job_id: str):
    job = pipeline.get_job(job_id)
    if job is None:
        raise HTTPException(404, detail={"code": "job_not_found", "message": "Job not found or expired"})
    if job["report"] is None:
        raise HTTPException(409, detail={"code": "report_not_ready", "message": f"Job status is '{job['status']}'"})
    return job["report"]


class FeedbackIn(BaseModel):
    rating: str = Field(pattern="^(up|down)$")
    comment: Optional[str] = Field(default=None, max_length=500)
    corrected_interpretation: Optional[dict] = None


@router.post("/jobs/{job_id}/feedback", status_code=201)
def post_feedback(job_id: str, body: FeedbackIn):
    """Human feedback on the interpretation. Becomes labelled data for the next training run."""
    s = get_settings()
    job = pipeline.get_job(job_id)
    if job is None:
        raise HTTPException(404, detail={"code": "job_not_found", "message": "Job not found or expired"})
    if job["report"] is None:
        raise HTTPException(409, detail={"code": "report_not_ready", "message": "No report to give feedback on"})
    corrected = None
    if body.corrected_interpretation is not None:
        try:
            corrected = LLMInterpretation.model_validate(body.corrected_interpretation).model_dump()
        except ValidationError as e:
            raise HTTPException(422, detail={"code": "invalid_correction", "message": str(e)[:300]})
    llm = job["report"].get("llm", {})
    record = {"job_id": job_id, "dataset_type": job["dataset_type"], "rating": body.rating, "comment": body.comment,
              "llm_status": llm.get("status"), "interpretation": llm.get("interpretation"), "corrected_interpretation": corrected,
              "app_version": s.app_version}
    if s.collect_training_data:
        record["llm_input"] = pipeline.get_llm_input(job_id)
    try:
        where = feedback_service.store("feedback", record, s)
    except Exception as e:
        raise HTTPException(500, detail={"code": "feedback_store_failed", "message": f"Could not store feedback: {type(e).__name__}"})
    telemetry.emit("feedback", job_id=job_id, rating=body.rating, llm_status=llm.get("status"))
    return {"stored": True, "location": where}
