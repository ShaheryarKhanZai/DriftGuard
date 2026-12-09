"""Data contracts for the interpreter model. Keep in sync with backend/schemas/schemas.py (a test enforces it)."""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

SEVERITIES = ("none", "low", "medium", "moderate", "high", "critical")
CONFIDENCES = ("low", "medium", "high")
DATASET_TYPES = ("tabular", "text", "vision", "timeseries", "audio")


class InterpreterInput(BaseModel):
    """What the backend sends to the interpreter (see docs/INTEGRATION_GUIDE.md section 4)."""
    model_config = ConfigDict(extra="allow")
    dataset_type: str
    overall: Dict[str, Any]
    metrics: Dict[str, Any] = Field(default_factory=dict)
    features: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[Any] = Field(default_factory=list)


class DriftAssessment(BaseModel):
    model_config = ConfigDict(extra="allow")
    drift_detected: bool
    severity: str
    confidence: str


class InterpreterOutput(BaseModel):
    model_config = ConfigDict(extra="allow")
    overall_conclusion: str
    drift_assessment: DriftAssessment
    findings: List[Any] = Field(default_factory=list)
    possible_causes: List[Any] = Field(default_factory=list)
    recommendations: List[Any] = Field(default_factory=list)
    limitations: List[Any] = Field(default_factory=list)


class TrainingRecord(BaseModel):
    """One JSONL line of the training dataset."""
    model_config = ConfigDict(extra="allow")
    id: str
    input: InterpreterInput
    output: InterpreterOutput
    source: str = "unknown"          # synthetic | curated | feedback
    meta: Dict[str, Any] = Field(default_factory=dict)


def norm_sev(s: Optional[str]) -> str:
    """medium and moderate are the same level."""
    s = str(s or "").lower()
    return "medium" if s == "moderate" else s
