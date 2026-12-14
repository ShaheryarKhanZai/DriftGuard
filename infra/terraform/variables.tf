variable "project" {
  type    = string
  default = "driftguard"
}
variable "environment" {
  type        = string
  description = "staging or production"
  validation {
    condition     = contains(["staging", "production"], var.environment)
    error_message = "environment must be staging or production."
  }
}

variable "github_oidc_repo" {
  description = "Immutable GitHub repository identity used in OIDC subject claims."
  type        = string
}

variable "aws_region" {
  type    = string
  default = "us-east-1"
}
variable "vpc_cidr" {
  type    = string
  default = "10.20.0.0/16"
}
variable "single_nat_gateway" {
  type        = bool
  default     = true
  description = "One NAT gateway (cheaper) or one per AZ (resilient)."
}

# Images
variable "create_ecr" {
  type        = bool
  default     = true
  description = "Create the ECR repositories. Only ONE environment should do this; the other looks them up."
}
variable "bootstrap_image_tag" {
  type        = string
  default     = "bootstrap"
  description = "Tag used in the first task definition. CD registers real revisions afterwards."
}

# Backend sizing. The drift models need RAM for embeddings and classifiers.
variable "backend_cpu" {
  type    = number
  default = 2048
}
variable "backend_memory" {
  type    = number
  default = 8192
}
variable "backend_ephemeral_gb" {
  type    = number
  default = 50
}
variable "frontend_desired_count" {
  type    = number
  default = 2
}
variable "max_upload_mb" {
  type    = number
  default = 200
}

# Traffic
variable "certificate_arn" {
  type        = string
  default     = ""
  description = "ACM certificate ARN. Empty means HTTP only (fine for a first test, not for real data)."
}
variable "alb_idle_timeout" {
  type    = number
  default = 300
}
variable "allowed_ingress_cidrs" {
  type        = list(string)
  default     = ["0.0.0.0/0"]
  description = "Who can reach the load balancer. Restrict this for internal use."
}

# ML / CT
variable "collect_training_data" {
  type    = bool
  default = false
}
variable "interpreter_endpoint_name" {
  type        = string
  default     = ""
  description = "SageMaker endpoint serving the interpreter. Empty until the first model is deployed."
}
variable "model_package_group" {
  type    = string
  default = "driftguard-interpreter"
}

# CI/CD
variable "github_repo" {
  type        = string
  description = "owner/repo that may assume the deploy roles"
}
variable "create_github_oidc_provider" {
  type        = bool
  default     = true
  description = "Set false if the account already has the GitHub OIDC provider."
}
variable "alert_email" {
  type    = string
  default = ""
}
variable "create_terraform_role" {
  type        = bool
  default     = true
  description = "Create a broad IAM role that the infra workflow can assume (needs approval in the infra-<env> GitHub environment). Leave false to run Terraform from a laptop."
}

variable "store_uploads" {
  type        = bool
  default     = true
  description = "Keep a copy of every uploaded reference/production ZIP or file set in the ML bucket under uploads/. These are RAW user datasets: tell your users (docs/SECURITY.md)."
}
variable "uploads_retention_days" {
  type        = number
  default     = 90
  description = "Delete stored uploads after this many days."
}
variable "auto_deploy_on_approval" {
  type        = bool
  default     = false
  description = "When a model package of the interpreter group is set to Approved in the SageMaker Model Registry, start the rollout automatically (needs github_dispatch_token)."
}
variable "github_dispatch_token" {
  type        = string
  default     = ""
  sensitive   = true
  description = "GitHub fine-grained token with 'Contents: write' on var.github_repo. Only used to send the repository_dispatch event that starts cd-model-auto.yml."
}
