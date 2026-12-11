#!/usr/bin/env bash
# Copies Terraform outputs into GitHub environment variables so the workflows know where to deploy.
# Usage: scripts/configure_github.sh <staging|production> <owner/repo> [interpreter-endpoint-name]
# Needs: gh (logged in, with admin rights on the repo), terraform or tofu, jq. Run it from the repository root.
set -euo pipefail
ENV_NAME="${1:?environment (staging|production)}"
REPO="${2:?owner/repo}"
ENDPOINT="${3:-}"
TF=$(command -v terraform || command -v tofu)
OUT=$(cd infra/terraform && "$TF" output -json)
get() { echo "$OUT" | jq -r ".$1.value"; }

gh api -X PUT "repos/$REPO/environments/$ENV_NAME" >/dev/null     # create the environment if needed
set_var() { gh variable set "$1" --env "$ENV_NAME" --repo "$REPO" --body "$2"; echo "set $1"; }

# Repository-level switch: the CD and monitor workflows skip themselves until this exists.
gh variable set AWS_ENABLED --repo "$REPO" --body true && echo "set AWS_ENABLED (repository)"

set_var AWS_ROLE_ARN        "$(get github_deploy_role_arn)"
set_var AWS_REGION          "${AWS_REGION:-$(aws configure get region || echo us-east-1)}"
set_var ECS_CLUSTER         "$(get ecs_cluster)"
set_var BACKEND_FAMILY      "$(get backend_task_family)"
set_var FRONTEND_FAMILY     "$(get frontend_task_family)"
set_var APP_URL             "$(get app_url)"
set_var ML_BUCKET           "$(get ml_bucket)"
set_var SAGEMAKER_ROLE_ARN  "$(get sagemaker_role_arn)"
set_var ROLLBACK_ALARMS     "$(echo "$OUT" | jq -r '.rollback_alarm_names.value | join(",")')"
[ -n "$ENDPOINT" ] && set_var INTERPRETER_ENDPOINT "$ENDPOINT"

# environments used by the workflows (reviewers are added in the GitHub UI, see docs/DEPLOY_AWS.md)
for e in "model-approval-$ENV_NAME" "model-deploy-$ENV_NAME" "infra-$ENV_NAME"; do gh api -X PUT "repos/$REPO/environments/$e" >/dev/null; echo "ensured environment $e"; done
echo "Done. Add required reviewers to: production, model-approval-production, infra-production. Leave model-deploy-<env> WITHOUT reviewers (approval happens in the model registry)."
