# Architecture

## What DriftGuard does

A user uploads two datasets (reference and production). DriftGuard validates them, measures drift with a model per data type, draws interactive charts, optionally asks a language model to interpret the numbers, and produces a printable report.

```mermaid
flowchart LR
  U[Browser<br/>React + Plotly] -->|upload ZIP or files| ALB
  ALB -->|/| FE[Frontend<br/>nginx static]
  ALB -->|/api, /generated| BE[Backend<br/>FastAPI]
  BE --> V[validate/*<br/>per data type]
  BE --> D[models/drift_models/*<br/>per data type]
  BE -->|numbers only| L{{Interpreter}}
  L -->|invoke| SM[SageMaker endpoint<br/>LoRA fine-tuned LLM]
  BE -->|feedback, interpretations| S3[(S3 ml bucket)]
  BE -->|JSON events| CW[CloudWatch<br/>metrics and alarms]
```

## Components

| Part | Where | Notes |
|---|---|---|
| UI | `frontend/` | Vite + React. Plotly is loaded on demand. Dark theme with a light print theme for PDF. |
| API | `backend/` | FastAPI. One job per analysis, run in a background thread. |
| Validation | `backend/validate/` | One script per data type. Checks the files are readable and fit the selected type. |
| Drift models | `backend/models/drift_models/` | Your detectors. They return scores, features, distributions, charts and figure specs. |
| Interpreter | `backend/models/llms/drift_interpreter.py` | Yours to add. Can call a remote endpoint with `remote_client.invoke_remote`. |
| CT pipeline | `mlops/` | Trains, evaluates, gates and registers the interpreter. See `docs/MLOPS.md`. |
| Infrastructure | `infra/terraform/` | AWS resources. See `docs/DEPLOY_AWS.md`. |
| Delivery | `.github/workflows/` | CI, CD for the app, CD for the ML pipeline, CT, model rollout, monitoring. |

## Job lifecycle

`extract -> validate -> drift -> plots -> llm -> report`

- Uploads are saved to a temp folder. ZIPs are extracted defensively (path traversal, symlinks, encrypted archives, size and ratio limits).
- A failed stage stops the job with a clear code and message. The LLM stage never fails a job: if the interpreter is missing or returns something invalid, the report says so and shows no interpretation.
- Temp files are deleted when the job ends. Plot images and job records expire after `JOB_TTL_MINUTES`.

## Important constraint: one backend task

Jobs are held in the memory of the backend process. That is why:

- the ECS service runs exactly **one** backend task, and the container runs one uvicorn worker;
- a deployment or crash loses jobs that are still running (finished reports are lost too, they are not stored);
- plot images are served from the container disk.

This is fine for a team tool and for a first release. To scale out, move job state to a database (DynamoDB or Postgres), plots and uploads to S3, and run the pipeline in worker tasks fed by a queue (SQS). The job code is already separated (`services/pipeline.py`), so that change is local.

## AWS topology

```mermaid
flowchart TB
  subgraph VPC
    subgraph Public subnets
      ALB[Application Load Balancer]
      NAT[NAT gateway]
    end
    subgraph Private subnets
      FE[ECS Fargate: frontend x2]
      BE[ECS Fargate: backend x1<br/>2-4 vCPU, 8-16 GB, 50 GB disk]
    end
  end
  ALB --> FE
  ALB --> BE
  BE --> S3[(S3: feedback, datasets, models)]
  BE -.->|InvokeEndpoint| SME[SageMaker endpoint]
  GH[GitHub Actions] -->|OIDC| IAM[IAM deploy role]
  IAM --> ECR[(ECR)]
  IAM --> BE
  IAM --> SMP[SageMaker Pipelines + Model Registry]
  SMP --> SME
  BE --> CW[CloudWatch logs, metric filters, alarms] --> SNS[SNS alerts]
```

- Private subnets for tasks, a public ALB, an S3 gateway endpoint so image and data traffic skips the NAT.
- Staging and production are two Terraform stacks (same code, different `.tfvars`) and two GitHub environments. They share ECR repositories, so production runs the **same image** that passed staging.
- The SageMaker endpoint is created by the model rollout workflow, not by Terraform, because a model changes far more often than infrastructure.

## Design decisions

| Decision | Why |
|---|---|
| ECS Fargate, not Kubernetes | No cluster to run. The app is two stateless containers. |
| One ALB, path routing | `/api` and `/generated` go to the backend, everything else to the UI. No CORS surprises. |
| Interpreter on SageMaker, not in the backend container | A GPU model has a different lifecycle, size and cost from the web app. The app only needs an HTTP call. |
| Rule-based baseline in `mlops/` only | It is a floor for the gates and a CI stand-in model. It is not used in the product, so the app never shows an invented interpretation. |
| No feature store | Features here are drift statistics computed per request and never reused across models. A store would add cost with no benefit. |

## Known gaps

- **No user authentication.** Anyone who can reach the load balancer can upload data. Restrict `allowed_ingress_cidrs`, put the ALB behind your VPN, or add ALB + Cognito/OIDC before exposing it. See `docs/SECURITY.md`.
- Reports are not stored. Export the PDF if you need to keep one.
- Drift models download pretrained encoders at first use if the optional packages are installed (`INSTALL_EXTRAS=true`). In a locked-down network, bake them into the image.
