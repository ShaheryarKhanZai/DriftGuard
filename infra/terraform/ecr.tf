locals {
  repos = ["backend", "frontend", "mlops", "serving"]
}

resource "aws_ecr_repository" "this" {
  for_each             = var.create_ecr ? toset(local.repos) : toset([])
  name                 = "${var.project}/${each.key}"
  image_tag_mutability = "IMMUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
  encryption_configuration {
    encryption_type = "AES256"
  }
}

data "aws_ecr_repository" "existing" {
  for_each = var.create_ecr ? toset([]) : toset(local.repos)
  name     = "${var.project}/${each.key}"
}

locals {
  ecr_urls = var.create_ecr ? { for k, r in aws_ecr_repository.this : k => r.repository_url } : { for k, r in data.aws_ecr_repository.existing : k => r.repository_url }
  ecr_arns = var.create_ecr ? [for r in aws_ecr_repository.this : r.arn] : [for r in data.aws_ecr_repository.existing : r.arn]
}

resource "aws_ecr_lifecycle_policy" "this" {
  for_each   = aws_ecr_repository.this
  repository = each.value.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the last 40 images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 40 }
      action       = { type = "expire" }
    }]
  })
}
