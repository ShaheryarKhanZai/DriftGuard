environment                 = "production"
aws_region                  = "us-east-1"
github_repo                 = "ShaheryarKhanZai/DriftGuard"
create_ecr                  = false # uses the repositories created by staging (same image digest is promoted)
create_github_oidc_provider = false
backend_cpu                 = 4096
backend_memory              = 16384
frontend_desired_count      = 2
single_nat_gateway          = false
collect_training_data       = true # only if your users agreed; see docs/SECURITY.md
github_oidc_repo = "ShaheryarKhanZai@98596168/DriftGuard@1488838388"
# certificate_arn          = "arn:aws:acm:us-east-1:123456789012:certificate/..."
# alert_email              = "you@example.com"
# interpreter_endpoint_name = "driftguard-interpreter"

# Keep a copy of every uploaded ZIP / file set in S3 (raw user data, see docs/SECURITY.md) and delete it after N days.
store_uploads          = true
uploads_retention_days = 90
# Set true once github_dispatch_token is passed (TF_VAR_github_dispatch_token). See docs/MLOPS.md.
auto_deploy_on_approval = false
