# Price landing pipeline: Kinesis Data Stream → Lambda (event source mapping)
# → S3 raw zone, with an SQS on-failure destination.
#
# CI applies this root ONLY to LocalStack, with localstack/localstack_override.tf
# copied in and localstack/ci.tfvars. Nothing here has been applied to a real
# AWS account. See README.md before running a real plan.

locals {
  function_name = "${var.name_prefix}-writer"
  app_dir       = "${path.module}/../../../apps"
}

# ---------------------------------------------------------------- storage --

resource "aws_s3_bucket" "landing" {
  bucket        = var.bucket_name
  force_destroy = var.force_destroy
}

resource "aws_s3_bucket_versioning" "landing" {
  bucket = aws_s3_bucket.landing.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "landing" {
  bucket = aws_s3_bucket.landing.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "landing" {
  bucket                  = aws_s3_bucket.landing.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_policy" "tls_only" {
  bucket = aws_s3_bucket.landing.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = [aws_s3_bucket.landing.arn, "${aws_s3_bucket.landing.arn}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })
  depends_on = [aws_s3_bucket_public_access_block.landing]
}

resource "aws_s3_bucket_lifecycle_configuration" "landing" {
  bucket = aws_s3_bucket.landing.id

  rule {
    id     = "raw-to-infrequent-access"
    status = "Enabled"
    filter {
      prefix = "raw/"
    }
    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }

  rule {
    id     = "expire-quarantine"
    status = "Enabled"
    filter {
      prefix = "quarantine/"
    }
    expiration {
      days = 90
    }
    noncurrent_version_expiration {
      noncurrent_days = 7
    }
  }

  depends_on = [aws_s3_bucket_versioning.landing]
}

# ----------------------------------------------------------------- stream --

resource "aws_kinesis_stream" "prices" {
  name             = "${var.name_prefix}-prices-v1"
  shard_count      = var.shard_count
  retention_period = var.stream_retention_hours
  encryption_type  = var.stream_encryption
  kms_key_id       = var.stream_encryption == "KMS" ? "alias/aws/kinesis" : null

  stream_mode_details {
    stream_mode = "PROVISIONED"
  }
}

resource "aws_sqs_queue" "landing_dlq" {
  name                      = "${var.name_prefix}-dlq"
  message_retention_seconds = 1209600
  sqs_managed_sse_enabled   = true
}

# ----------------------------------------------------------------- lambda --

data "archive_file" "landing" {
  type        = "zip"
  output_path = "${path.module}/build/landing_lambda.zip"

  source {
    content  = file("${local.app_dir}/aws_landing/handler.py")
    filename = "handler.py"
  }
  source {
    content  = file("${local.app_dir}/aws_landing/landing.py")
    filename = "landing.py"
  }
  source {
    content  = file("${local.app_dir}/api/price_event_contract.py")
    filename = "price_event_contract.py"
  }
}

data "aws_iam_policy_document" "assume_lambda" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "landing" {
  name               = "${local.function_name}-role"
  assume_role_policy = data.aws_iam_policy_document.assume_lambda.json
}

# Least privilege: read this stream, write only the two landing prefixes,
# send failed batch metadata to this DLQ, write this function's logs.
data "aws_iam_policy_document" "landing" {
  statement {
    sid = "ReadPriceStream"
    actions = [
      "kinesis:DescribeStream",
      "kinesis:DescribeStreamSummary",
      "kinesis:GetRecords",
      "kinesis:GetShardIterator",
      "kinesis:ListShards",
    ]
    resources = [aws_kinesis_stream.prices.arn]
  }
  statement {
    sid       = "ListStreams"
    actions   = ["kinesis:ListStreams"]
    resources = ["*"]
  }
  statement {
    sid     = "WriteLandingPrefixes"
    actions = ["s3:PutObject"]
    resources = [
      "${aws_s3_bucket.landing.arn}/raw/prices/v1/*",
      "${aws_s3_bucket.landing.arn}/quarantine/prices/v1/*",
    ]
  }
  statement {
    sid       = "OnFailureDestination"
    actions   = ["sqs:SendMessage"]
    resources = [aws_sqs_queue.landing_dlq.arn]
  }
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.landing.arn}:*"]
  }
}

resource "aws_iam_role_policy" "landing" {
  name   = "${local.function_name}-policy"
  role   = aws_iam_role.landing.id
  policy = data.aws_iam_policy_document.landing.json
}

resource "aws_cloudwatch_log_group" "landing" {
  name              = "/aws/lambda/${local.function_name}"
  retention_in_days = 14
}

resource "aws_lambda_function" "landing" {
  function_name    = local.function_name
  role             = aws_iam_role.landing.arn
  runtime          = "python3.12"
  handler          = "handler.lambda_handler"
  filename         = data.archive_file.landing.output_path
  source_code_hash = data.archive_file.landing.output_base64sha256
  timeout          = 60
  memory_size      = var.lambda_memory_mb
  architectures    = ["x86_64"]

  environment {
    variables = {
      LANDING_BUCKET = aws_s3_bucket.landing.bucket
      LOG_LEVEL      = "INFO"
    }
  }

  depends_on = [aws_iam_role_policy.landing, aws_cloudwatch_log_group.landing]
}

resource "aws_lambda_event_source_mapping" "prices" {
  event_source_arn                   = aws_kinesis_stream.prices.arn
  function_name                      = aws_lambda_function.landing.arn
  starting_position                  = "TRIM_HORIZON"
  batch_size                         = var.batch_size
  maximum_batching_window_in_seconds = 1
  parallelization_factor             = 1
  bisect_batch_on_function_error     = true
  maximum_retry_attempts             = 3
  maximum_record_age_in_seconds      = 3600
  function_response_types            = ["ReportBatchItemFailures"]

  destination_config {
    on_failure {
      destination_arn = aws_sqs_queue.landing_dlq.arn
    }
  }
}
