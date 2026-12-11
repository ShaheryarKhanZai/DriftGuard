# DriftGuard

Find out whether the data your model sees in production still looks like the data it was built on.

Upload a **reference** and a **production** dataset (tabular, text, images, time series or audio). DriftGuard checks that the files fit the chosen type, measures drift with a dedicated model per data type, shows interactive charts, optionally asks a language model to explain the numbers, and gives you a report you can print to PDF.

- React dashboard (dark theme, Plotly charts) and FastAPI backend
- Five drift models: tabular, text, vision, time series, audio
- Safe uploads: one ZIP or plain files per side, validated for relevance
- Interpreter hook with strict output contract. It never invents an interpretation
- **CI/CD/CT (MLOps level 2):** tested pipelines, gated model releases, human approval, canary rollout, monitoring that can start retraining
- Terraform for AWS (ECS Fargate, ALB, S3, ECR, SageMaker, CloudWatch) and GitHub Actions with OIDC

## Contents

[Quick start](#quick-start) · [Using the app](#using-the-app) · [Configuration](#configuration) · [Project layout](#project-layout) · [Testing](#testing) · [CI/CD/CT](#cicdct) · [Deploy on AWS](#deploy-on-aws) · [Documentation](#documentation) · [Limits](#known-limits)

## Quick start

### Docker (easiest)

```bash
docker compose up --build        # UI on http://localhost:8080
```

### Without Docker

Backend (Python 3.10+):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Frontend (Node 18+):

```bash
cd frontend
npm install
npm run dev                                              # http://localhost:5173, proxies /api to :8000
```

Try it without waiting for large models: `DRIFT_ENCODER=light uvicorn main:app` uses small offline encoders. With `auto` (default) the drift models use pretrained encoders when the optional packages are installed (see `backend/models/drift_models/README.md`).

## Using the app

1. Choose the data type.
2. Add the reference dataset and the production dataset. Each side is either **one ZIP** or **one or more plain files** (CSV, Parquet, images, WAV, ...). The app rejects files that do not fit the type and says which type they look like.
3. Watch the stages: extract, validate, drift, plots, interpret, report.
4. Read the dashboard: overall score and severity, drift types, feature table (sort, filter), distribution and time-series charts, detailed figures (hover, zoom, toggle series), interpretation, warnings.
5. **Export PDF / Print** and choose "Save as PDF". The print view switches to a light theme.
6. Rate the interpretation. Corrections you submit can become training data (see `docs/MLOPS.md`).

## Configuration

Environment variables, see `backend/.env.example` for the full list.

| Variable | Default | Meaning |
|---|---|---|
| `MAX_UPLOAD_MB` / `MAX_EXTRACTED_MB` / `MAX_FILES_PER_ZIP` | 200 / 1000 / 20000 | Upload and extraction limits |
| `CORS_ORIGINS` | `http://localhost:5173` | Allowed browser origins |
| `JOB_TTL_MINUTES` | 120 | How long jobs and plots are kept |
| `DRIFT_ENCODER` | `auto` | `light` = offline stand-in encoders |
| `ENABLE_MOCK_RESULTS` | `false` | UI development only: fake results if scripts are missing |
| `COLLECT_TRAINING_DATA` | `false` | Store numeric summaries and model output for training. Opt-in |
| `FEEDBACK_DIR` / `FEEDBACK_S3_URI` | local dir / empty | Where feedback is written |
| `INTERPRETER_ENDPOINT_NAME` / `INTERPRETER_URL` | empty | Remote interpreter (SageMaker or HTTP) |
| `UPLOADS_S3_URI` | empty | Copy uploaded inputs to S3 (raw data; see docs/SECURITY.md) |
| `INTERPRETER_ADAPTER_DIR` | `models/llms/adapter` | Local interpreter: LoRA adapter folder from the training notebook (see INTEGRATION_GUIDE 4c) |
| `APP_VERSION` | `dev` | Shown by `/api/health`, set to the git sha in CI |

Frontend: `VITE_API_BASE_URL` (empty in development).

## Project layout

```
backend/                 FastAPI app
  api/ services/ schemas/    routes, pipeline orchestration, contracts
  validate/                  one validator per data type
  models/drift_models/       the five drift detectors (+ shared core)
  models/llms/               interpreter hook + remote client
frontend/                React dashboard
mlops/                   continuous training for the interpreter
  driftguard_mlops/          data validation, splits, training, evaluation, gates, registry, monitor, SageMaker pipeline, deploy
  serving/ Dockerfile        inference container and training image
  config/pipeline.yaml       thresholds and hyperparameters
  golden/                    cases every model must pass
infra/
  bootstrap/                 Terraform state bucket and lock table
  terraform/                 AWS stack, environments/{staging,production}.tfvars
.github/workflows/       ci, cd-app, cd-pipeline, ct, cd-model, monitor, infra
scripts/                 smoke_test.py, configure_github.sh
docs/                    architecture, MLOps, AWS deployment, operations, security, integration guide
```

## Testing

```bash
make test             # backend (48) + mlops (31)
make ct-smoke         # the whole CT flow on synthetic data, no AWS
make lint
```

- Backend tests include **end-to-end runs of all five real drift models** through the API (offline encoders).
- MLOps tests cover data validation, gates, the registry and deploy logic (with fakes), the SageMaker pipeline definition (built offline), and a **CPU training run** on a tiny random model that proves the training and generation code path.
- `scripts/smoke_test.py` runs against any deployed URL.

## CI/CD/CT

| Workflow | Starts when | What it does |
|---|---|---|
| `ci.yml` | pull request, push to main | lint, tests, frontend build, Docker build + Trivy scan, secrets scan, Terraform validate, workflow lint. One required check: `ci-ok` |
| `cd-app.yml` | CI passed on main | build images once, deploy staging, smoke test, **approval**, deploy production, auto rollback |
| `cd-pipeline.yml` | `mlops/**` changes on main | build training and serving images, update the SageMaker pipeline (staging, then production after approval) |
| `ct.yml` | monitor, schedule (opt-in), manual | build dataset, run pipeline: validate data, split, train, evaluate with gates, register. Then **approval** and rollout |
| `cd-model.yml` | after CT, or manual | approve a model package, canary rollout with alarm-based rollback, golden smoke test |
| `monitor.yml` | daily | checks new labelled data, thumbs-down rate, input drift. Starts `ct.yml` if needed |
| `infra.yml` | infra pull requests, manual | Terraform plan, and apply on explicit request (optional) |

How the loop works and what the gates check: [docs/MLOPS.md](docs/MLOPS.md).

## Deploy on AWS

Step-by-step guide: [docs/DEPLOY_AWS.md](docs/DEPLOY_AWS.md). In short: bootstrap Terraform state, apply staging and production stacks, run `scripts/configure_github.sh`, add reviewers to the GitHub environments, push to `main`.

The Terraform and workflows are checked statically and by tests with fakes, but have not been applied to a live AWS account. Plan before you apply.

## Documentation

| Document | For |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the parts fit, AWS layout, design decisions, scaling path |
| [docs/MLOPS.md](docs/MLOPS.md) | CT loop, data, gates, registry, rollout, monitoring |
| [docs/DEPLOY_AWS.md](docs/DEPLOY_AWS.md) | Deployment guide |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Runbook, alarms, rollbacks |
| [docs/SECURITY.md](docs/SECURITY.md) | Data handling, controls, hardening checklist |
| [docs/INTEGRATION_GUIDE.md](docs/INTEGRATION_GUIDE.md) | Contracts for validators, drift scripts, interpreter, API |
| [mlops/README.md](mlops/README.md) | MLOps package quick reference |

## Known limits

- **No login.** Restrict network access or add authentication before real use (`docs/SECURITY.md`).
- **One backend task.** Jobs live in memory, so deployments and crashes lose running jobs, and reports are not stored. Scaling out needs external job state (`docs/ARCHITECTURE.md`).
- The interpreter model is not included. The app runs without it and says so.
- The offline model gates measure faithfulness to the numbers, not quality of advice. Approval stays manual.
- Drift scores come from a classifier-based method. They show how separable the datasets are, not what share of data drifted, and small samples give weak results (the models warn about this).
