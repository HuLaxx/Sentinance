variable "region" {
  description = "AWS region."
  type        = string
  default     = "eu-west-2"
}

variable "name_prefix" {
  description = "Prefix for every resource name."
  type        = string
  default     = "sentinance-landing"
}

variable "bucket_name" {
  description = "Globally unique landing bucket name."
  type        = string
  default     = "sentinance-price-landing-dev"
}

variable "shard_count" {
  description = "Provisioned Kinesis shards. Producers key by source:symbol."
  type        = number
  default     = 2
}

variable "stream_retention_hours" {
  description = "Kinesis retention; the replay window if landing falls behind."
  type        = number
  default     = 24
}

variable "stream_encryption" {
  description = "KMS (default, uses the AWS-managed key) or NONE (LocalStack CI only)."
  type        = string
  default     = "KMS"

  validation {
    condition     = contains(["KMS", "NONE"], var.stream_encryption)
    error_message = "stream_encryption must be KMS or NONE."
  }
}

variable "batch_size" {
  description = "Records per Lambda invocation from the event source mapping."
  type        = number
  default     = 100
}

variable "lambda_memory_mb" {
  type    = number
  default = 256
}

variable "force_destroy" {
  description = "Allow destroying a non-empty bucket. Only true for disposable LocalStack runs."
  type        = bool
  default     = false
}
