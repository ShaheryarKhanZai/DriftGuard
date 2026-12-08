from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class DriftAssessment(BaseModel):
    model_config = ConfigDict(extra="allow")
    drift_detected: bool
    severity: str
    confidence: str


class LLMInterpretation(BaseModel):
    """Contract for models/llms/drift_interpreter.py::interpret_drift output."""
    model_config = ConfigDict(extra="allow")
    overall_conclusion: str
    drift_assessment: DriftAssessment
    findings: List[Any] = Field(default_factory=list)
    possible_causes: List[Any] = Field(default_factory=list)
    recommendations: List[Any] = Field(default_factory=list)
    limitations: List[Any] = Field(default_factory=list)


class JobCreated(BaseModel):
    job_id: str


class JobError(BaseModel):
    stage: str
    code: str
    message: str
    details: Optional[Any] = None


class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: int
    stage: Optional[str] = None
    stages: List[Dict[str, Any]]
    dataset_type: str
    files: Dict[str, Any]
    validation: Optional[Dict[str, Any]] = None
    error: Optional[JobError] = None
    report: Optional[Dict[str, Any]] = None
    created_at: str


class DatasetType(BaseModel):
    id: str
    label: str
    accepts: str
