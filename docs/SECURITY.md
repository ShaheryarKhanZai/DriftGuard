# Security and data handling

## Read this before exposing the app

DriftGuard has **no authentication**. Anyone who can reach the URL can upload files and run analyses, which uses your CPU and memory. Before using real data:

1. Set `allowed_ingress_cidrs` to the networks that need access (office, VPN), or
2. put an authenticating layer in front (ALB with Cognito or an OIDC provider, or an identity-aware proxy), and
3. use HTTPS (`certificate_arn`).

## What the app stores

| Data | Stored? | Where |
|---|---|---|
| Uploaded datasets | Only during the job. Deleted when it ends. | Container temp disk |
| Plot images | Until the job expires (`JOB_TTL_MINUTES`, 120 min) | Container disk |
| Reports and job state | In memory only | Lost on restart |
| Feedback (thumbs, comments, corrections) | Yes, when a user clicks | S3 `app/feedback/` |
| Interpretation records (numeric summary + feature names + model output) | Only if `COLLECT_TRAINING_DATA=true` | S3 `app/interpretations/` |
| **Uploaded reference / production files (ZIP or plain files), RAW data** | Only if `UPLOADS_S3_URI` is set (Terraform `store_uploads`, on by default) | S3 `uploads/<type>/<date>/<job_id>/`, deleted after `uploads_retention_days` (90) |

Column or feature names can reveal business information. Collection is off by default, and should be turned on only with the data owners' agreement. Uploaded files are copied to the private, encrypted ML bucket only when `UPLOADS_S3_URI` is set (`store_uploads = false` in Terraform turns it off). They are raw user data: tell users, keep the retention short, and restrict who can read `uploads/`. The copy is best effort and never changes a job's result. Nothing else (reports, extracted data) is written to S3.

## Controls in place

- Upload handling: file size limits, ZIP path traversal and symlink rejection, encrypted archive rejection, zip-bomb ratio check, extraction size limit, file-count limit, safe file names for plain uploads.
- Containers run as a non-root user. Images are scanned in CI (Trivy, HIGH and CRITICAL fail the build) and on push to ECR.
- No long-lived cloud credentials: GitHub signs in with OIDC, and the trust policy only accepts this repository and named environments.
- Least-privilege task roles: the backend can only write to `app/*` in the bucket and call the one interpreter endpoint.
- S3: private, versioned, encrypted, TLS-only. Secrets scanning (gitleaks) runs in CI.
- Production deployments, model approvals and infrastructure changes require reviewer approval in GitHub.

## Hardening checklist (not done for you)

- [ ] Authentication in front of the load balancer
- [ ] AWS WAF on the load balancer (rate limits, size limits)
- [ ] Pin GitHub Actions to commit SHAs (dependabot can keep them updated)
- [ ] Separate AWS accounts for staging and production (then replicate ECR images instead of sharing)
- [ ] Private VPC endpoints for ECR, CloudWatch Logs and SageMaker runtime (removes most NAT traffic)
- [ ] KMS customer-managed keys for S3 and logs
- [ ] VPC-only SageMaker jobs and endpoint (`VpcConfig`), model weights mirrored in your own S3
- [ ] Scope down the optional Terraform role (`create_terraform_role` grants AdministratorAccess)
- [ ] Image signing and verification

## Reporting a vulnerability

Add your contact address here before publishing the repository.
