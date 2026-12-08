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

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_extracted_bytes(self) -> int:
        return self.max_extracted_mb * 1024 * 1024


def get_settings() -> Settings:
    return Settings()
