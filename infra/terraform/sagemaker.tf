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
