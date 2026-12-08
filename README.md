# DriftGuard

React + FastAPI app: upload a Reference and a Production dataset (one ZIP or plain files each),
validate that they fit the chosen type, run the drift model, show a dashboard and printable report,
and (optionally) send the numbers to your local LLM.

Included: drift models for tabular, text, vision, time series and audio (`backend/models/drift_models/`).
Not included: the LLM interpreter (`backend/models/llms/drift_interpreter.py`). See `docs/INTEGRATION_GUIDE.md`.

## Run

Backend (Python 3.10+):

    cd backend
    python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000

Frontend (Node 18+):

    cd frontend
    npm install
    npm run dev          # http://localhost:5173 (proxies /api to :8000)

Tests: `cd backend && python -m pytest` (the end-to-end tests run the real drift models with offline encoders; they need torch and matplotlib).

## Drift models

- Output: overall score and severity (`none|low|moderate|high|critical`), drift-type summary, per-feature findings, distributions, charts and PNG plots.
- Install optional packages for better quality: `transformers` (text), `torchvision` (vision), `tensorflow_hub` (audio). Without them the models fall back to simpler encoders and the report says so.
- `DRIFT_ENCODER=light` forces offline stand-in encoders (fast, no downloads). First run with `auto` may download models.
- `drift_score` is a classifier-based separability score, not a percentage of drifted data.
- Quality scales with sample size. The models warn below ~200 samples per dataset.

## Uploads

- Each side takes one ZIP, or one or more plain files (csv, parquet, images, wav, ...). Not both.
- The server checks that the files match the selected type and shows a hint if they look like another type.

## Config (env vars, see `backend/.env.example`)

| Var | Default | Meaning |
|---|---|---|
| MAX_UPLOAD_MB | 200 | Max size per uploaded ZIP |
| MAX_EXTRACTED_MB | 1000 | Max extracted size per ZIP |
| MAX_FILES_PER_ZIP | 20000 | Max files per ZIP |
| MAX_COMPRESSION_RATIO | 200 | Zip-bomb guard |
| MAX_VALIDATE_ITEMS | 5000 | Max images/audio/text files checked |
| CORS_ORIGINS | http://localhost:5173 | Comma-separated |
| GENERATED_DIR | backend/generated | Plot images served at /generated |
| JOB_TTL_MINUTES | 120 | Jobs and plots are purged after this |
| MAX_LLM_FEATURES | 50 | Features sent to the LLM |
| ENABLE_MOCK_RESULTS | false | UI-dev only. Fakes missing drift/LLM scripts |
| DRIFT_ENCODER / DRIFT_WORK_DIR / DRIFT_MAX_SAMPLES | auto / temp / per type | Drift model settings |

Frontend: `VITE_API_BASE_URL` (empty in dev).

## How it behaves without your scripts

- Drift script missing (only if you delete one): job fails with a clear message naming the expected file.
- LLM script missing: report still builds, with a notice. Nothing is invented.
- To preview the UI: `ENABLE_MOCK_RESULTS=true uvicorn main:app`. A banner shows in the UI.

## Notes

- Jobs are stored in memory (single process). Use one worker. Restarting loses jobs.
- Uploaded data is deleted after each job. Generated plots live until the TTL.
- PDF export uses the browser print dialog ("Save as PDF") with a print stylesheet.
