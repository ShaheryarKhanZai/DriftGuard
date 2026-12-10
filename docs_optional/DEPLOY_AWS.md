# Deploying DriftGuard on AWS

This guide takes you from an empty AWS account to a running staging and production environment with automated delivery. Plan on half a day the first time, plus waiting for quota approvals if you enable the interpreter.

> **Status:** the Terraform, workflows and deploy scripts were checked statically (format, cross-references, workflow lint) and by tests with fakes. They have **not** been applied to a real AWS account by the author. Expect to fix small things on the first run, and read each `terraform plan` before you apply.

## 1. What you will have

- A VPC with public and private subnets, one load balancer, and two ECS Fargate services (frontend, backend).
- An S3 bucket for ML data, ECR repositories, CloudWatch logs, metrics, alarms and a dashboard, an SNS alert topic.
- GitHub Actions that deploy with short-lived AWS credentials (OIDC). No AWS keys are stored in GitHub.
- Optional (phase 2): a SageMaker pipeline for continuous training and a SageMaker endpoint for the interpreter.

Rough monthly cost for an always-on environment, **approximate, check the AWS pricing calculator**: NAT gateway about 35 USD, load balancer about 20 USD, backend task (2 vCPU, 8 GB) about 85 USD, frontend tasks about 10 USD each, logs and S3 a few USD. A SageMaker endpoint on `ml.g5.xlarge` costs about 700 USD per month if left running, and each training run costs the instance price times its duration. Staging can be stopped when idle (set the ECS desired counts to 0) and the endpoint can be deleted between experiments.

## 2. Prerequisites

| Need | Notes |
|---|---|
| AWS account and an admin-level login for the first setup | A separate account per environment is better; this guide uses one account with two stacks. |
| Tools | Terraform >= 1.6 (or OpenTofu), AWS CLI v2, GitHub CLI `gh`, `jq`. Docker is not needed locally. |
| A GitHub repository with this code | Admin rights on it. |
| (Phase 2) SageMaker quotas | Request `ml.g5.2xlarge for processing job usage`, `training job usage`, and `ml.g5.xlarge for endpoint usage` in Service Quotas. New accounts often have 0. Approval can take days. |

Choose one region and use it everywhere (examples use `us-east-1`).

## 3. Put the code on GitHub

```bash
git init && git add . && git commit -m "DriftGuard"
gh repo create YOUR_ORG/driftguard --private --source=. --push
```

Edit `infra/terraform/environments/staging.tfvars` and `production.tfvars`: set `github_repo = "YOUR_ORG/driftguard"`. Commit.

## 4. Create the Terraform state storage (once)

```bash
cd infra/bootstrap
terraform init && terraform apply
# note the outputs: state_bucket and lock_table
```

## 5. Create staging

```bash
cd ../terraform
cp backend.hcl.example staging.hcl     # edit bucket, dynamodb_table, region; key = driftguard/staging/terraform.tfstate
terraform init -backend-config=staging.hcl
terraform plan  -var-file=environments/staging.tfvars
terraform apply -var-file=environments/staging.tfvars
```

Staging creates the ECR repositories and the GitHub OIDC provider. Expect the ECS tasks to fail to start at this point: the `bootstrap` image tag does not exist yet. The first delivery run (step 8) fixes that.

## 6. Connect GitHub to AWS

```bash
cd ../..                                   # repository root
gh auth login
scripts/configure_github.sh staging YOUR_ORG/driftguard
```

This creates the GitHub environment `staging` with these variables (read from Terraform outputs): `AWS_ROLE_ARN`, `AWS_REGION`, `ECS_CLUSTER`, `BACKEND_FAMILY`, `FRONTEND_FAMILY`, `APP_URL`, `ML_BUCKET`, `SAGEMAKER_ROLE_ARN`, `ROLLBACK_ALARMS`. It also creates `model-approval-staging` and `infra-staging`.

## 7. Create production

```bash
cd infra/terraform
terraform init -reconfigure -backend-config=production.hcl     # key = driftguard/production/terraform.tfstate
terraform apply -var-file=environments/production.tfvars
cd ../.. && scripts/configure_github.sh production YOUR_ORG/driftguard
```

Production reuses staging's ECR repositories and OIDC provider (`create_ecr = false`), so apply staging first.

In GitHub, open **Settings -> Environments** and add **required reviewers** to `production`, `model-approval-production` and `infra-production`. Then **Settings -> Branches**: protect `main` and require the status check `ci-ok`.

## 8. First delivery

Push to `main` (or run **CD app** from the Actions tab).

1. `CI` runs tests, scans and image builds.
2. `CD app` builds the backend and frontend images once, tags them with the commit sha, pushes to ECR.
3. It deploys to staging, waits for the services to become stable, then runs `scripts/smoke_test.py`: UI served, API version equals the commit, mock mode off, and one real analysis completes.
4. It waits for a reviewer to approve **production**, then repeats the same steps with the same images.
5. If a deployment or smoke test fails, the previous task definitions are restored automatically.

Open the `app_url` output (also the `APP_URL` variable) and run an analysis.

## 9. HTTPS, domain and access control

Do this before real data goes in.

1. Request a certificate in **ACM** for your domain (DNS validation).
2. Set `certificate_arn` in the tfvars file and apply. HTTP then redirects to HTTPS.
3. Create a DNS alias record (Route 53 or your DNS) pointing to `alb_dns_name`.
4. Update the GitHub variable `APP_URL` to the https URL.
5. **Restrict access.** DriftGuard has no login. Set `allowed_ingress_cidrs` to your office or VPN ranges, or add authentication in front of it (ALB with Cognito or an OIDC provider). See `docs/SECURITY.md`.

## 10. Alerts

Set `alert_email` and apply, then confirm the subscription email. Alarms cover 5xx errors, unhealthy backend, memory, many failed jobs, and interpreter output that breaks the contract.

## 11. Phase 2: the interpreter and continuous training

Skip this until the app works. The app runs fine without an interpreter and says so in the report.

1. **Choose an endpoint name** and put it in the tfvars (`interpreter_endpoint_name = "driftguard-interpreter"`). Apply. This creates the invoke permission and the rollback alarms before the endpoint exists.
2. Run `scripts/configure_github.sh <env> YOUR_ORG/driftguard driftguard-interpreter` to set `INTERPRETER_ENDPOINT` and `ROLLBACK_ALARMS`.
3. **Training data.** Upload reviewed examples to `s3://<ML_BUCKET>/ct/curated/` (JSONL, format in `mlops/driftguard_mlops/contracts.py`). To collect user corrections, set `collect_training_data = true` only if your users agreed, and apply.
4. Run the workflow **CD ml pipeline**. It builds the training and serving images and creates the SageMaker pipeline `driftguard-interpreter-ct`.
5. Run the workflow **CT**. Watch the job summary: data validation, training, evaluation, gate result.
6. If the model passes the gates it is registered and the job **waits for approval** in `model-approval-production`. Approve to roll it out. The first rollout creates the endpoint (this can take 10 to 20 minutes). Later ones use a canary.
7. **Connect the app.** Nothing to write: `backend/models/llms/drift_interpreter.py` is in the repo. The ECS task already has `INTERPRETER_ENDPOINT_NAME` and the IAM permission, so the app calls the SageMaker endpoint (remote mode). The local-model packages (`backend/requirements-llm.txt`) are **not** needed on AWS. After the endpoint exists, check `GET /api/health`: `llm_script` is `true`.
8. From now on `monitor.yml` runs daily and can start `CT` by itself.

### Using the model trained in the Kaggle notebook (instead of the CT pipeline)

1. Make sure the serving image exists in ECR (run **CD ml pipeline** once; it also needs the SageMaker quotas above only for training, not for this path).
2. Upload `adapter.zip` from the notebook output: `aws s3 cp adapter.zip s3://<ML_BUCKET>/ct/uploads/adapter.zip`.
3. Run the workflow **Register notebook model** (environment, `adapter_s3_uri`). It validates the adapter and registers a `PendingManualApproval` package.
4. Approve the package. Either approve the **CD model** job in GitHub (`model-approval-<env>`), or approve it in the SageMaker Model Registry. With `auto_deploy_on_approval = true` (below), the registry approval starts the rollout by itself.
5. The first rollout creates the endpoint (10 to 20 minutes, needs the `ml.g5.xlarge` endpoint quota). Later ones use a canary with automatic rollback.

### Automatic rollout when a package is approved in the registry (optional)

1. GitHub: create a fine-grained token limited to this repo with **Contents: Read and write**.
2. `export TF_VAR_github_dispatch_token=<token>` and set `auto_deploy_on_approval = true` in the tfvars. Apply.
3. Run `scripts/configure_github.sh` again (it ensures the environment `model-deploy-<env>`; do not add reviewers to it).
4. Test: approve a package with `aws sagemaker update-model-package --model-package-arn <arn> --model-approval-status Approved` and watch **CD model (auto, on registry approval)** in the Actions tab.

### Uploaded inputs in S3

`store_uploads = true` (default) copies every uploaded ZIP or file set to `s3://<ML_BUCKET>/uploads/...` and deletes it after `uploads_retention_days` (90). These are raw user datasets: see `docs/SECURITY.md`. Set `store_uploads = false` to turn it off.

## 12. Verify

- [ ] `GET /api/health` shows the commit sha as `version`, all five drift scripts `true`, `mock_enabled: false`.
- [ ] An analysis of each data type completes.
- [ ] CloudWatch dashboard `driftguard-<env>` shows `JobCompleted`.
- [ ] A forced failure (upload a wrong file type) shows the validation message and increments `JobFailed`.
- [ ] You received the test alert (set an alarm to a low threshold once, or publish to the SNS topic by hand).
- [ ] You can roll back: re-run **CD app** with an older commit sha.

## 13. Day-two operations

See `docs/OPERATIONS.md` for runbooks. Key facts: deployments interrupt running jobs (jobs live in memory), logs are in `/ecs/driftguard-<env>/backend`, and the cheapest way to stop spending is to set the ECS desired counts to 0 and delete the SageMaker endpoint.

## 14. Tear down

```bash
# Delete the endpoint first, if you created one
aws sagemaker delete-endpoint --endpoint-name driftguard-interpreter
# Empty the buckets (versioned, so use the console or a tool that deletes versions), then:
cd infra/terraform && terraform destroy -var-file=environments/production.tfvars
terraform init -reconfigure -backend-config=staging.hcl && terraform destroy -var-file=environments/staging.tfvars
```

ECR repositories with images and S3 buckets with data must be emptied before Terraform can delete them.

## 15. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `terraform apply` fails on OIDC provider "already exists" | The account already has it. Set `create_github_oidc_provider = false`. |
| GitHub job: "Not authorized to perform sts:AssumeRoleWithWebIdentity" | The job's environment name must match the trust policy: `staging`, `production`, or `model-approval-<env>`. Check `github_repo` in tfvars is exactly `owner/repo`. |
| ECS tasks stop with "CannotPullContainerError" | No image with that tag yet. Run **CD app**. |
| Backend task killed (OOM) on large uploads | Raise `backend_memory` (and CPU), or lower `MAX_UPLOAD_MB`. |
| Upload fails at about 1 minute | Idle timeout. `alb_idle_timeout` defaults to 300 s. Very large files need a direct-to-S3 upload design. |
| Deploy waits forever on the backend | Health check path `/api/health` fails: read the task logs. The first start can take a minute (imports torch). |
| Pipeline step "ResourceLimitExceeded" | Missing SageMaker instance quota (step 2). |
| Auto deploy never starts after approval | Check: `auto_deploy_on_approval = true` applied, the token has Contents: write, the workflow file is on the default branch (`repository_dispatch` only runs from there), and the EventBridge rule `driftguard-<env>-model-approved` shows invocations. |
| Endpoint answers 422 "trained on ... only" | The data type is not in the model's contract (time series is not in the dataset). Add data and retrain. |
| Endpoint answers 502 "may have been cut off" | The adapter was trained with a low `MAX_NEW_TOKENS`; the serving floor is 1200. If it persists, retrain with the updated notebook. |
| `Evaluate` fails to load the model | Training did not save an adapter. Open the `Train` step logs. |
| `CT` stops with "No curated data" | Upload your examples to `ct/curated/` (step 11.3). |
| Reports disappear after a deploy | Expected, jobs are in memory. Export the PDF, or deploy at quiet times. |
