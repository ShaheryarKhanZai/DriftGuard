resource "aws_sns_topic" "alerts" {
  name = "${local.name}-alerts"
}

resource "aws_sns_topic_subscription" "email" {
  count     = var.alert_email == "" ? 0 : 1
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

data "aws_iam_policy_document" "alerts" {
  statement {
    actions   = ["sns:Publish"]
    resources = [aws_sns_topic.alerts.arn]
    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com", "cloudwatch.amazonaws.com"]
    }
  }
}
resource "aws_sns_topic_policy" "alerts" {
  arn    = aws_sns_topic.alerts.arn
  policy = data.aws_iam_policy_document.alerts.json
}

# Metrics from the app's structured log events (docs/MLOPS.md, "Monitoring")
locals {
  log_metrics = {
    JobCompleted  = "\"event\": \"job_completed\""
    JobFailed     = "\"event\": \"job_failed\""
    LlmInvalid    = "\"llm_status\": \"invalid_response\""
    LlmFailed     = "\"llm_status\": \"failed\""
    FeedbackDown  = "\"rating\": \"down\""
    FeedbackTotal = "\"event\": \"feedback\""
  }
}

resource "aws_cloudwatch_log_metric_filter" "app" {
  for_each       = local.log_metrics
  name           = "${local.name}-${each.key}"
  log_group_name = aws_cloudwatch_log_group.backend.name
  pattern        = each.value
  metric_transformation {
    name          = each.key
    namespace     = "DriftGuard/${var.environment}"
    value         = "1"
    default_value = "0"
  }
}

resource "aws_cloudwatch_metric_alarm" "alb_5xx" {
  alarm_name          = "${local.name}-alb-5xx"
  namespace           = "AWS/ApplicationELB"
  metric_name         = "HTTPCode_Target_5XX_Count"
  dimensions          = { LoadBalancer = aws_lb.this.arn_suffix }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 5
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
  ok_actions          = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "backend_unhealthy" {
  alarm_name          = "${local.name}-backend-unhealthy"
  namespace           = "AWS/ApplicationELB"
  metric_name         = "UnHealthyHostCount"
  dimensions          = { LoadBalancer = aws_lb.this.arn_suffix, TargetGroup = aws_lb_target_group.backend.arn_suffix }
  statistic           = "Maximum"
  period              = 60
  evaluation_periods  = 3
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "backend_memory" {
  alarm_name          = "${local.name}-backend-memory"
  namespace           = "AWS/ECS"
  metric_name         = "MemoryUtilization"
  dimensions          = { ClusterName = aws_ecs_cluster.this.name, ServiceName = "backend" }
  statistic           = "Average"
  period              = 300
  evaluation_periods  = 2
  threshold           = 85
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "job_failures" {
  alarm_name          = "${local.name}-job-failures"
  namespace           = "DriftGuard/${var.environment}"
  metric_name         = "JobFailed"
  statistic           = "Sum"
  period              = 900
  evaluation_periods  = 1
  threshold           = 10
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
  alarm_description   = "Many analysis jobs are failing. Check validation errors versus drift script errors in the backend logs."
}

resource "aws_cloudwatch_metric_alarm" "llm_invalid" {
  alarm_name          = "${local.name}-interpreter-invalid-output"
  namespace           = "DriftGuard/${var.environment}"
  metric_name         = "LlmInvalid"
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 1
  threshold           = 3
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
  alarm_description   = "The interpreter returns output that breaks the contract. Consider rolling back the model or starting a CT run."
}

# Alarms watched during a canary rollout. If one fires, SageMaker rolls the endpoint back.
resource "aws_cloudwatch_metric_alarm" "endpoint_5xx" {
  count               = var.interpreter_endpoint_name == "" ? 0 : 1
  alarm_name          = "${local.name}-interpreter-5xx"
  namespace           = "AWS/SageMaker"
  metric_name         = "Invocation5XXErrors"
  dimensions          = { EndpointName = var.interpreter_endpoint_name, VariantName = "AllTraffic" }
  statistic           = "Sum"
  period              = 60
  evaluation_periods  = 2
  threshold           = 3
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "endpoint_latency" {
  count               = var.interpreter_endpoint_name == "" ? 0 : 1
  alarm_name          = "${local.name}-interpreter-latency"
  namespace           = "AWS/SageMaker"
  metric_name         = "ModelLatency"
  dimensions          = { EndpointName = var.interpreter_endpoint_name, VariantName = "AllTraffic" }
  extended_statistic  = "p95"
  period              = 60
  evaluation_periods  = 3
  threshold           = 30000000 # microseconds
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_dashboard" "this" {
  dashboard_name = local.name
  dashboard_body = jsonencode({
    widgets = [
      { type = "metric", x = 0, y = 0, width = 12, height = 6, properties = { title = "Jobs", region = var.aws_region, stat = "Sum", period = 300,
      metrics = [["DriftGuard/${var.environment}", "JobCompleted"], [".", "JobFailed"]] } },
      { type = "metric", x = 12, y = 0, width = 12, height = 6, properties = { title = "Interpreter quality signals", region = var.aws_region, stat = "Sum", period = 3600,
      metrics = [["DriftGuard/${var.environment}", "LlmInvalid"], [".", "FeedbackDown"], [".", "FeedbackTotal"]] } },
      { type = "metric", x = 0, y = 6, width = 12, height = 6, properties = { title = "Backend CPU and memory", region = var.aws_region, stat = "Average", period = 300,
      metrics = [["AWS/ECS", "CPUUtilization", "ClusterName", aws_ecs_cluster.this.name, "ServiceName", "backend"], [".", "MemoryUtilization", ".", ".", ".", "."]] } },
      { type = "metric", x = 12, y = 6, width = 12, height = 6, properties = { title = "Load balancer", region = var.aws_region, stat = "Sum", period = 300,
      metrics = [["AWS/ApplicationELB", "RequestCount", "LoadBalancer", aws_lb.this.arn_suffix], [".", "HTTPCode_Target_5XX_Count", ".", "."]] } },
    ]
  })
}
