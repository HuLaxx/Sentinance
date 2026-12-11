output "bucket" {
  value = aws_s3_bucket.landing.bucket
}

output "stream_name" {
  value = aws_kinesis_stream.prices.name
}

output "stream_arn" {
  value = aws_kinesis_stream.prices.arn
}

output "function_name" {
  value = aws_lambda_function.landing.function_name
}

output "dlq_url" {
  value = aws_sqs_queue.landing_dlq.url
}
