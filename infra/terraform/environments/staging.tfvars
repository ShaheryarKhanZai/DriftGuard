environment                 = "staging"
aws_region                  = "us-east-1"
github_repo                 = "ShaheryarKhanZai/DriftGuard"
create_ecr                  = true # staging owns the ECR repositories
create_github_oidc_provider = true # once per AWS account
backend_cpu                 = 2048
backend_memory              = 8192
frontend_desired_count      = 1
single_nat_gateway          = true
collect_training_data       = false
github_oidc_repo = "ShaheryarKhanZai@98596168/DriftGuard@1488838388"
# certificate_arn          = "arn:aws:acm:us-east-1:123456789012:certificate/..."
# alert_email              = "you@example.com"

# Keep a copy of every uploaded ZIP / file set in S3 (raw user data, see docs/SECURITY.md) and delete it after N days.
store_uploads          = true
uploads_retention_days = 90
# Set true once github_dispatch_token is passed (TF_VAR_github_dispatch_token). See docs/MLOPS.md.
auto_deploy_on_approval = false
