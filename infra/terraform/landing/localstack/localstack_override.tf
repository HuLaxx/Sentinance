# Copied into the root by CI ONLY, so Terraform talks to LocalStack on
# localhost with dummy credentials. Never commit this file next to main.tf.
provider "aws" {
  access_key                  = "test"
  secret_key                  = "test"
  skip_credentials_validation = true
  skip_metadata_api_check     = true
  skip_requesting_account_id  = true
  s3_use_path_style           = true

  endpoints {
    iam     = "http://localhost:4566"
    kinesis = "http://localhost:4566"
    lambda  = "http://localhost:4566"
    logs    = "http://localhost:4566"
    s3      = "http://localhost:4566"
    sqs     = "http://localhost:4566"
    sts     = "http://localhost:4566"
  }
}
