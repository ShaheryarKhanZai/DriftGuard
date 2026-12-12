"""Environment-based configuration. Read on every call so tests can override env vars."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


class Settings:
    def __init__(self) -> None:
        self.max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "200"))
        self.max_extracted_mb = int(os.getenv("MAX_EXTRACTED_MB", "1000"))
        self.max_files = int(os.getenv("MAX_FILES_PER_ZIP", "20000"))
        self.max_compression_ratio = float(os.getenv("MAX_COMPRESSION_RATIO", "200"))
        self.cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
        self.generated_dir = Path(os.getenv("GENERATED_DIR", str(BASE_DIR / "generated")))
        self.temp_root = os.getenv("TEMP_ROOT") or None
        self.job_ttl_minutes = int(os.getenv("JOB_TTL_MINUTES", "120"))
        self.max_llm_features = int(os.getenv("MAX_LLM_FEATURES", "50"))
        # Mock responses are for UI development only and are OFF by default.
        self.enable_mock_results = _bool("ENABLE_MOCK_RESULTS", False)
        # If the LLM interpreter is missing or fails, show a rule-based (if/else) interpretation instead of nothing.
        self.rule_based_fallback = _bool("RULE_BASED_FALLBACK", True)
        # Continuous-training data loop (see docs/MLOPS.md). Feedback is stored when a user clicks it.
        # Interpretation records (numeric drift summary + model output) are stored only if COLLECT_TRAINING_DATA=true.
        self.feedback_dir = Path(os.getenv("FEEDBACK_DIR", str(BASE_DIR / "feedback")))
        self.feedback_s3_uri = os.getenv("FEEDBACK_S3_URI") or None   # e.g. s3://bucket/prefix
        self.collect_training_data = _bool("COLLECT_TRAINING_DATA", False)
        # Copy of every uploaded ZIP / file set for audit and future training data. Off unless set. See services/upload_store.py.
        self.uploads_s3_uri = os.getenv("UPLOADS_S3_URI") or None     # e.g. s3://bucket/uploads
        self.app_version = os.getenv("APP_VERSION", "dev")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_extracted_bytes(self) -> int:
        return self.max_extracted_mb * 1024 * 1024


def get_settings() -> Settings:
    return Settings()
