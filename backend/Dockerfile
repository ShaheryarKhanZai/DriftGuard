# DriftGuard API. Build context: backend/
FROM python:3.13-slim AS base

ARG APP_VERSION=dev
ARG INSTALL_EXTRAS=false
ARG INSTALL_LLM=false

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_VERSION=${APP_VERSION} \
    DRIFT_WORK_DIR=/tmp/drift_work \
    GENERATED_DIR=/app/generated \
    FEEDBACK_DIR=/app/feedback \
    MPLCONFIGDIR=/tmp/mpl

RUN apt-get update \
 && apt-get upgrade -y \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-llm.txt ./

# CPU-only torch keeps this fast and small. The drift models do not need a GPU.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1" \
 && pip install -r requirements.txt \
 && if [ "$INSTALL_EXTRAS" = "true" ]; then \
      pip install transformers torchvision soundfile librosa vaderSentiment langdetect jsonschema tqdm; \
    fi \
 && if [ "$INSTALL_LLM" = "true" ]; then pip install -r requirements-llm.txt; fi \
 && python -m pip install --no-cache-dir --upgrade "setuptools>=78.1.1"

COPY . .

RUN useradd --create-home --uid 10001 app \
 && mkdir -p /app/generated /app/feedback /tmp/drift_work /tmp/mpl \
 && chown -R app /app /tmp/drift_work /tmp/mpl

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS http://localhost:8000/api/health || exit 1

# One worker on purpose: jobs are kept in memory (see docs/ARCHITECTURE.md).
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "120"]