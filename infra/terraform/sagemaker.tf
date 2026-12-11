resource "aws_sagemaker_model_package_group" "interpreter" {
  model_package_group_name        = var.model_package_group
  model_package_group_description = "DriftGuard interpreter models (LoRA adapters) and their evaluation results"
}

# Tell people when a candidate needs approval, and when a CT run fails
resource "aws_cloudwatch_event_rule" "model_state" {
  name = "${local.name}-model-package-state"
  event_pattern = jsonencode({
    source        = ["aws.sagemaker"]
    "detail-type" = ["SageMaker Model Package State Change"]
    detail        = { ModelPackageGroupName = [var.model_package_group] }
  })
}
resource "aws_cloudwatch_event_target" "model_state" {
  rule = aws_cloudwatch_event_rule.model_state.name
  arn  = aws_sns_topic.alerts.arn
}

resource "aws_cloudwatch_event_rule" "pipeline_failed" {
  name = "${local.name}-ct-pipeline-failed"
  event_pattern = jsonencode({
    source        = ["aws.sagemaker"]
    "detail-type" = ["SageMaker Model Building Pipeline Execution Status Change"]
    detail        = { currentPipelineExecutionStatus = ["Failed"] }
  })
}
resource "aws_cloudwatch_event_target" "pipeline_failed" {
  rule = aws_cloudwatch_event_rule.pipeline_failed.name
  arn  = aws_sns_topic.alerts.arn
}

# Approve a model package in the registry -> GitHub Actions deploys it (canary, rollback, smoke test).
# EventBridge sends a repository_dispatch event; .github/workflows/cd-model-auto.yml picks it up.
locals {
  auto_deploy = var.auto_deploy_on_approval ? 1 : 0
}

resource "aws_cloudwatch_event_connection" "github" {
  count              = local.auto_deploy
  name               = "${local.name}-github-dispatch"
  authorization_type = "API_KEY"
  auth_parameters {
    api_key {
      key   = "Authorization"
      value = "Bearer ${var.github_dispatch_token}"
    }
    invocation_http_parameters {
      header {
        key   = "Accept"
        value = "application/vnd.github+json"
      }
      header {
        key   = "User-Agent"
        value = "driftguard-eventbridge"
      }
      header {
        key   = "X-GitHub-Api-Version"
        value = "2022-11-28"
      }
    }
  }
  lifecycle {
    precondition {
      condition     = var.github_dispatch_token != ""
      error_message = "auto_deploy_on_approval needs github_dispatch_token."
    }
  }
}

resource "aws_cloudwatch_event_api_destination" "github" {
  count                            = local.auto_deploy
  name                             = "${local.name}-github-dispatch"
  connection_arn                   = aws_cloudwatch_event_connection.github[0].arn
  invocation_endpoint              = "https://api.github.com/repos/${var.github_repo}/dispatches"
  http_method                      = "POST"
  invocation_rate_limit_per_second = 1
}

resource "aws_cloudwatch_event_rule" "model_approved" {
  count = local.auto_deploy
  name  = "${local.name}-model-approved"
  event_pattern = jsonencode({
    source        = ["aws.sagemaker"]
    "detail-type" = ["SageMaker Model Package State Change"]
    detail        = { ModelPackageGroupName = [var.model_package_group], ModelApprovalStatus = ["Approved"] }
  })
}

data "aws_iam_policy_document" "events_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com"]
    }
  }
}
resource "aws_iam_role" "events_dispatch" {
  count              = local.auto_deploy
  name               = "${local.name}-events-dispatch"
  assume_role_policy = data.aws_iam_policy_document.events_assume.json
}
resource "aws_iam_role_policy" "events_dispatch" {
  count = local.auto_deploy
  name  = "invoke-github-destination"
  role  = aws_iam_role.events_dispatch[0].id
  policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "events:InvokeApiDestination", Resource = aws_cloudwatch_event_api_destination.github[0].arn }]
  })
}

resource "aws_cloudwatch_event_target" "model_approved" {
  count    = local.auto_deploy
  rule     = aws_cloudwatch_event_rule.model_approved[0].name
  arn      = aws_cloudwatch_event_api_destination.github[0].arn
  role_arn = aws_iam_role.events_dispatch[0].arn
  input_transformer {
    input_paths    = { arn = "$.detail.ModelPackageArn" }
    input_template = "{\"event_type\":\"model-approved\",\"client_payload\":{\"package_arn\":\"<arn>\",\"environment\":\"${var.environment}\"}}"
  }
  retry_policy {
    maximum_retry_attempts       = 5
    maximum_event_age_in_seconds = 3600
  }
}
