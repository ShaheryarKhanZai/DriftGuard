# MLOps (level 2): CI/CD and continuous training

This follows the "MLOps level 2" idea: the whole ML pipeline is automated, tested and delivered like code, and it re-runs by itself when something changes.

## What is a "model" here?

| Part | Trained? | How it is managed |
|---|---|---|
| Drift detectors (`backend/models/drift_models/`) | No. They fit a classifier **per comparison** at request time. Nothing is stored. | Normal software: code review, tests, CI/CD. |
| **Interpreter** (a language model that explains the drift numbers) | **Yes.** LoRA/QLoRA fine-tune of an open model. | **This document.** Continuous training, registry, gated rollout, monitoring. |

So CT applies to the interpreter. If you later add a trained model that is reused across requests (for example a learned drift-severity calibrator), it plugs into the same pipeline.

## Level 2 checklist

| Level 2 element | Where it lives |
|---|---|
| Source control for code, config and pipeline | Git. `mlops/config/pipeline.yaml` holds thresholds and hyperparameters. |
| Automated tests for pipeline components | `mlops/tests/` (data validation, splits, evaluation, gates, registry, monitor, CPU training smoke, pipeline definition). Run in `ci.yml`. |
| CI: build, test, scan | `.github/workflows/ci.yml` (lint, tests, image build + scan, secrets scan, infra validate, one required status check `ci-ok`). |
| CD of the **pipeline** (not just the model) | `cd-pipeline.yml` builds the training and serving images and updates the SageMaker pipeline. |
| CD of the **app** | `cd-app.yml` + `_deploy-env.yml`: build once, staging, smoke test, approval, production, automatic rollback. |
| Automated training pipeline | `mlops/driftguard_mlops/sagemaker_pipeline.py` (SageMaker Pipelines). |
| Data validation before training | `data_validation.py`, first pipeline step. A failure stops the run. |
| Model validation before release | `evaluate.py` + `gates.py`, the `Evaluate` step. |
| Metadata and experiment tracking | SageMaker Pipelines lineage, each run's S3 folder `ct/runs/<execution-id>/`, metrics stored with the model package. |
| Model registry with approval | SageMaker Model Registry, group `driftguard-interpreter`. Status flow: `PendingManualApproval -> Approved/Rejected`. |
| Automated triggers | Schedule, new data, quality drop, input drift, manual (see below). |
| Safe rollout and rollback | Canary traffic shift, CloudWatch alarms for automatic rollback, golden-case smoke test, restore of the previous config. |
| Production monitoring that feeds back into training | Structured app events, CloudWatch metrics and alarms, `monitor.yml`. |
| Feature store | Not used, on purpose (see `ARCHITECTURE.md`). |

## The continuous training loop

```mermaid
flowchart LR
  A[App users] -->|feedback, corrections| S3[(S3 app/feedback)]
  A -->|interpretation records<br/>if COLLECT_TRAINING_DATA| S3
  S3 --> M[monitor.yml daily]
  M -->|trigger| CT[ct.yml]
  CT --> BD[build dataset<br/>curated + corrections]
  BD --> P
  subgraph P[SageMaker pipeline]
    V[ValidateData] --> SP[SplitData] --> T[Train LoRA] --> E[Evaluate + gates]
    E -->|pass| R[Register: PendingManualApproval]
    E -->|fail| X[Stop: nothing registered]
  end
  R --> AP{Human approval<br/>GitHub environment}
  AP -->|approve| D[Canary deploy + smoke test]
  D --> EP[SageMaker endpoint]
  EP --> A
```

## Triggers

| Trigger | How | Setting |
|---|---|---|
| New labelled data | `monitor.yml` counts corrected interpretations since the champion was trained | `monitoring.min_new_labelled_examples` (200) |
| Quality drop | Share of thumbs-down among rated interpretations in the last window | `max_thumbs_down_rate` (25%), at least `min_feedback_for_quality_check` ratings |
| Input drift | PSI on the interpreter's own numeric inputs and shift in the data-type mix versus the training profile saved with the champion | `psi_alert` (0.25), `dataset_type_tvd_alert` (0.2) |
| Schedule | Weekly cron in `ct.yml`. Off unless the repository variable `CT_WEEKLY_REFRESH` is `true` | |
| Manual | Run the **CT** workflow, choose environment, dataset, base model, hyperparameters | |
| Cool-down | `monitor.yml` skips if a run started less than `min_days_between_runs` ago | 3 days |

## Training data

Three sources, in order of trust:

1. **Curated examples**: reviewed `TrainingRecord` lines (`mlops/driftguard_mlops/contracts.py`) in `s3://<ml-bucket>/ct/curated/*.jsonl`. Start here. You need a few hundred to start (the config requires 300) covering all five data types.
2. **Human corrections**: when a user thumbs-down an interpretation and submits a corrected one, it becomes a label. Needs `COLLECT_TRAINING_DATA=true` so the numeric input is stored too.
3. **Approved interpretations** (optional, `--include-approved`): thumbs-up outputs that also pass the automatic checks. Off by default, because training on a model's own unreviewed output reinforces its mistakes.

`python -m driftguard_mlops.make_sample_data` makes synthetic records. They exist **only** to smoke-test the pipeline. Do not train a model you intend to use on them.

What is stored: numeric drift summaries, feature (column) names, and model output. Never the uploaded datasets. Column names can still be sensitive, which is why collection is opt-in.

The golden set (`mlops/golden/golden_cases.jsonl`) is hand-written, never used for training (overlapping inputs are removed from the data), and every model must pass all of it. Add a case whenever you find a real mistake.

## Validation gates

**Data gate** (`data_validation.py`): enough records, schema valid, unique ids, few duplicate inputs, labels consistent with the input severity (label noise check), at least 3 severity classes, all five data types present, no email-like strings, no golden-set leakage.

**Model gate** (`gates.py`, thresholds in `pipeline.yaml`). Measured on a held-out test set that never reaches training (hash-based split by record id, stable as data grows):

| Check | Default |
|---|---|
| Output is valid JSON and matches the contract | >= 99% |
| Severity equals the severity in the input numbers | >= 90% |
| `drift_detected` flag equals the input | >= 95% |
| Features named in findings exist in the input | >= 98% |
| Decimal numbers quoted in findings appear in the input | >= 90% |
| Drift found means findings and recommendations are present | >= 90% |
| p95 latency | <= 20 s |
| Each data type separately (when it has >= 5 test cases) | contract >= 95%, severity >= 80% |
| Not worse than the rule baseline | severity, numeric grounding |
| Not worse than the current champion | tolerances in `max_regression_vs_champion` |
| All golden cases | 100% |

These measure whether the interpreter **stays faithful to the numbers**. They do not measure whether the advice is wise or well written. That needs human review, which is why the final approval is manual and why thumbs-up/down feedback is collected.

## Registry and approval

A model that passes is registered as `PendingManualApproval` with its metrics, gate report, base model, hyperparameters and git sha. SNS tells you (EventBridge rule). Approving happens in the `cd-model.yml` job: it is bound to the GitHub environment `model-approval-<env>`, which has required reviewers. Approving the job marks the package `Approved` and starts the rollout.

### Automatic rollout when a package is approved

Besides the GitHub-environment approval above, you can approve **in the registry** (SageMaker Studio, console, or
`aws sagemaker update-model-package --model-package-arn <arn> --model-approval-status Approved`). With `auto_deploy_on_approval = true` in
Terraform, an EventBridge rule sends `repository_dispatch` (`model-approved`) to GitHub, and `cd-model-auto.yml` runs the same rollout below
without a second approval. Setup:

1. Create a fine-grained GitHub token with **Contents: write** on this repo only.
2. `terraform apply -var-file=environments/<env>.tfvars -var auto_deploy_on_approval=true -var github_dispatch_token=...` (or `TF_VAR_github_dispatch_token`).
3. Create the GitHub environment `model-deploy-<env>` (no reviewers needed; approval already happened in the registry).

The deploy is idempotent: a package already on the endpoint (tag `deployed_to`) is skipped, so duplicate events and the manual path do not deploy twice.
Only packages of the interpreter's model group are accepted. Anyone who can approve a package in the registry can now put a model into production: restrict
`sagemaker:UpdateModelPackage` accordingly.

### Models trained in the Kaggle notebook

1. Upload the notebook's `adapter.zip` to S3 (`aws s3 cp adapter.zip s3://<ml-bucket>/ct/uploads/adapter.zip`).
2. Run the **Register notebook model** workflow with that URI. It checks the adapter (needs `driftguard_contract.json`), packs `model.tar.gz`, and registers a
   `PendingManualApproval` package with the serving image. Locally: `python -m driftguard_mlops.cli register-adapter --adapter adapter.zip --s3-prefix s3://<bucket>/ct/adapters --inference-image <ecr>/driftguard/serving:<tag>`.
3. Approve the package. The rollout above starts. The serving container reads the system prompt, chat-template flags, stop tokens and trained data types from the contract,
   so it prompts the model exactly as in training, and it refuses data types the model was not trained on (currently: no time series).

## Rollout

1. New model, endpoint config and (for an existing endpoint) a **canary**: 10% of capacity for 5 minutes (configurable).
2. CloudWatch alarms (5xx errors, latency) watch the canary. If one fires, SageMaker rolls back by itself.
3. After the shift, the golden cases are sent through the live endpoint. If any fails, the previous endpoint config is restored and the package is marked `Rejected`.
4. The serving container refuses to return output that breaks the contract or contradicts the input severity. The app then shows the error instead of an interpretation.

Manual rollback: re-run **CD model** with the previous package ARN, or `aws sagemaker update-endpoint` with the previous config name (printed in the deploy log).

## Monitoring

The backend prints JSON events (`DG_EVENT {...}`): `job_completed`, `job_failed`, `feedback`. CloudWatch metric filters turn them into metrics in the namespace `DriftGuard/<env>` (`JobCompleted`, `JobFailed`, `LlmInvalid`, `LlmFailed`, `FeedbackDown`, `FeedbackTotal`). Alarms and a dashboard are created by Terraform. Quality and input-drift checks that need history run in `monitor.yml`.

## Reproducibility

A run is described by: git sha (pipeline code, config, golden set, images tagged with the sha), dataset S3 URI (versioned bucket, each run builds `ct/datasets/<run-id>/`), base model id and seed. These are stored as pipeline parameters and model package metadata. Base models are pulled by id at training time; pin a revision or mirror the weights in S3 if you need exact reruns.

## Running pieces locally

```bash
make ct-smoke                                   # whole flow on synthetic data, no AWS
cd mlops && python -m pytest                    # all pipeline tests incl. a CPU training smoke
python -m driftguard_mlops.cli train --train t.jsonl --validation v.jsonl --model-dir out --dry-run
```

## What is tested and what is not

Tested in CI and here: all pipeline logic, the gates, the registry calls (against fakes), the deploy flow (against fakes), the SageMaker pipeline definition (built offline and inspected), and the training and generation code path on a tiny random model on CPU.

**Not tested** (needs AWS or a GPU): a real SageMaker pipeline run, QLoRA on a GPU, the serving container, an actual endpoint rollout. Expect to fix small things on the first real run. Do the first run with a small base model (for example a 0.5B model) and a short schedule before using a larger one.
