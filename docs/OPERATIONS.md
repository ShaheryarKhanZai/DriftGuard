# Operations runbook

## Where to look

| What | Where |
|---|---|
| Backend logs | CloudWatch group `/ecs/driftguard-<env>/backend`. Search `DG_EVENT` for structured events. |
| Dashboard | CloudWatch dashboard `driftguard-<env>` |
| Alerts | SNS topic `driftguard-<env>-alerts` (email subscription via `alert_email`) |
| CT runs | GitHub Actions workflow **CT**, SageMaker Studio / console -> Pipelines -> `driftguard-interpreter-ct` |
| Model versions | SageMaker -> Model registry -> `driftguard-interpreter` |
| Run artifacts | `s3://<ml-bucket>/ct/runs/<execution-id>/` (evaluation.json, predictions, validation report) |

## Alarms and what to do

| Alarm | Meaning | First steps |
|---|---|---|
| `alb-5xx` | Backend returned server errors | Backend logs around the time. A crash loop usually means memory: check `backend-memory`. |
| `backend-unhealthy` | Load balancer sees no healthy backend | ECS service events. If a deploy caused it, re-run **CD app** with the previous sha. |
| `backend-memory` | Over 85% for 10 minutes | Large analyses. Increase `backend_memory` in tfvars and apply. |
| `job-failures` | 10 or more failed jobs in 15 minutes | Look at `job_failed` events: `stage` and `code`. `validation_failed` is user data, `drift_*` is a script problem, `unexpected_error` is a bug. |
| `interpreter-invalid-output` | 3+ responses in an hour broke the contract or the severity rule | Check endpoint logs. If it started after a rollout, roll back (below). Add the failing case to the golden set. |
| `interpreter-5xx`, `interpreter-latency` | Also watched during a canary. Firing during a rollout makes SageMaker roll back by itself | Look at the CloudWatch logs of the endpoint. |

## Common tasks

**Roll back the app.** Actions -> **CD app** -> Run workflow -> `sha` = a known good commit. (Images for old shas stay in ECR until the lifecycle policy removes them, 40 images are kept.)

**Roll back the interpreter.** Actions -> **CD model** -> Run workflow with the ARN of the previous Approved package. Or in the console, set the endpoint to the previous endpoint config.

**Start training by hand.** Actions -> **CT** -> Run workflow. Give a reason; it is recorded in the run summary.

**Stop spending.** `aws ecs update-service --cluster driftguard-<env> --service backend --desired-count 0` (and `frontend`). Delete the SageMaker endpoint when idle. Re-run **CD app** to bring services back (it does not reset the desired count, set it to 1 first).

**Change limits.** Upload size and job limits are environment variables on the task definition (`MAX_UPLOAD_MB`, ...). Change them in `ecs.tf` and apply, then deploy.

**Rotate access.** There are no long-lived AWS keys. To revoke GitHub's access, delete the IAM role `driftguard-<env>-gha-deploy` or change `github_repo`.

## After an incident

Add a test or a golden case that would have caught it. If the interpreter caused it, the golden set is the cheapest place: one JSON line in `mlops/golden/golden_cases.jsonl`, and every future model must pass it.

## Routine

- Weekly: look at the dashboard, the share of thumbs-down, and the dependabot pull requests.
- After every CT run that was rejected by the gates: read `evaluation.json` to see which check failed. A rejection is the system working, not a failure.
- Quarterly: review IAM roles, rotate nothing (no secrets), re-check the cost, update the base model if a better open one exists (run it through the same gates).
