output "app_url" {
  value = local.public_url
}
output "alb_dns_name" {
  value = aws_lb.this.dns_name
}
output "ecr_repository_urls" {
  value = local.ecr_urls
}
output "ml_bucket" {
  value = aws_s3_bucket.ml.id
}
output "ecs_cluster" {
  value = aws_ecs_cluster.this.name
}
output "backend_task_family" {
  value = aws_ecs_task_definition.backend.family
}
output "frontend_task_family" {
  value = aws_ecs_task_definition.frontend.family
}
output "github_deploy_role_arn" {
  value = aws_iam_role.gha_deploy.arn
}
output "sagemaker_role_arn" {
  value = aws_iam_role.sagemaker.arn
}
output "alerts_topic_arn" {
  value = aws_sns_topic.alerts.arn
}
output "rollback_alarm_names" {
  value = concat(aws_cloudwatch_metric_alarm.endpoint_5xx[*].alarm_name, aws_cloudwatch_metric_alarm.endpoint_latency[*].alarm_name)
}
output "model_package_group" {
  value = aws_sagemaker_model_package_group.interpreter.model_package_group_name
}
output "github_terraform_role_arn" {
  value = var.create_terraform_role ? aws_iam_role.gha_terraform[0].arn : ""
}
