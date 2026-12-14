resource "aws_ecs_cluster" "this" {
  name = local.name
  setting {
    name  = "containerInsights"
    value = "enabled"
  }
}

resource "aws_cloudwatch_log_group" "backend" {
  name              = "/ecs/${local.name}/backend"
  retention_in_days = 30
}
resource "aws_cloudwatch_log_group" "frontend" {
  name              = "/ecs/${local.name}/frontend"
  retention_in_days = 14
}

locals {
  public_url = local.https ? "https://${aws_lb.this.dns_name}" : "http://${aws_lb.this.dns_name}"
}

resource "aws_ecs_task_definition" "backend" {
  family                   = "${local.name}-backend"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.backend_cpu
  memory                   = var.backend_memory
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  task_role_arn            = aws_iam_role.backend_task.arn

  ephemeral_storage {
    size_in_gib = var.backend_ephemeral_gb
  }

  container_definitions = jsonencode([{
    name         = "backend"
    image        = "${local.ecr_urls["backend"]}:${var.bootstrap_image_tag}"
    essential    = true
    stopTimeout  = 120
    portMappings = [{ containerPort = 8000, protocol = "tcp" }]
    environment = [
      { name = "AWS_REGION", value = var.aws_region },
      { name = "APP_VERSION", value = var.bootstrap_image_tag },
      { name = "CORS_ORIGINS", value = local.public_url },
      { name = "MAX_UPLOAD_MB", value = tostring(var.max_upload_mb) },
      { name = "FEEDBACK_S3_URI", value = "s3://${aws_s3_bucket.ml.id}/app" },
      { name = "UPLOADS_S3_URI", value = var.store_uploads ? "s3://${aws_s3_bucket.ml.id}/uploads" : "" },
      { name = "COLLECT_TRAINING_DATA", value = tostring(var.collect_training_data) },
      { name = "INTERPRETER_ENDPOINT_NAME", value = var.interpreter_endpoint_name },
      { name = "ENABLE_MOCK_RESULTS", value = "false" },
    ]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.backend.name
        awslogs-region        = var.aws_region
        awslogs-stream-prefix = "backend"
      }
    }
  }])
}

resource "aws_ecs_task_definition" "frontend" {
  family                   = "${local.name}-frontend"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 256
  memory                   = 512
  execution_role_arn       = aws_iam_role.ecs_execution.arn

  container_definitions = jsonencode([{
    name         = "frontend"
    image        = "${local.ecr_urls["frontend"]}:${var.bootstrap_image_tag}"
    environment = [
      {
        name  = "BACKEND_URL"
        value = "http://127.0.0.1:8000"
      }
    ]
    essential    = true
    portMappings = [{ containerPort = 80, protocol = "tcp" }]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.frontend.name
        awslogs-region        = var.aws_region
        awslogs-stream-prefix = "frontend"
      }
    }
  }])
}

# The backend keeps jobs in memory, so it MUST run as a single task (see docs/ARCHITECTURE.md).
resource "aws_ecs_service" "backend" {
  name                               = "backend"
  cluster                            = aws_ecs_cluster.this.id
  task_definition                    = aws_ecs_task_definition.backend.arn
  desired_count                      = 1
  launch_type                        = "FARGATE"
  deployment_minimum_healthy_percent = 100
  deployment_maximum_percent         = 200
  health_check_grace_period_seconds  = 120

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }
  network_configuration {
    subnets         = module.vpc.private_subnets
    security_groups = [aws_security_group.backend.id]
  }
  load_balancer {
    target_group_arn = aws_lb_target_group.backend.arn
    container_name   = "backend"
    container_port   = 8000
  }
  depends_on = [aws_lb_listener_rule.backend]

  lifecycle {
    ignore_changes = [task_definition, desired_count] # CD owns the running revision
  }
}

resource "aws_ecs_service" "frontend" {
  name                               = "frontend"
  cluster                            = aws_ecs_cluster.this.id
  task_definition                    = aws_ecs_task_definition.frontend.arn
  desired_count                      = var.frontend_desired_count
  launch_type                        = "FARGATE"
  deployment_minimum_healthy_percent = 100
  deployment_maximum_percent         = 200

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }
  network_configuration {
    subnets         = module.vpc.private_subnets
    security_groups = [aws_security_group.frontend.id]
  }
  load_balancer {
    target_group_arn = aws_lb_target_group.frontend.arn
    container_name   = "frontend"
    container_port   = 80
  }
  depends_on = [aws_lb_listener.http]

  lifecycle {
    ignore_changes = [task_definition, desired_count]
  }
}
