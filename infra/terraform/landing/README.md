# Price landing pipeline: Kinesis → Lambda → S3 (Terraform)

This root provisions the AWS half of the price pipeline:

- a **Kinesis Data Stream** (`<prefix>-prices-v1`). It is provisioned with
  `shard_count` shards and KMS encryption by default. Producers key records by
  `source:symbol`.
- a **Lambda** (`<prefix>-writer`, python3.12). It is built from
  [`apps/aws_landing/handler.py`](../../../apps/aws_landing/handler.py),
  [`landing.py`](../../../apps/aws_landing/landing.py) and the shared
  [`price_event_contract.py`](../../../apps/api/price_event_contract.py),
  with no third-party dependencies.
- a **Kinesis event source mapping**: `TRIM_HORIZON`, batch size 100 and a
  1 s batching window. It also sets `ReportBatchItemFailures`,
  `bisect_batch_on_function_error`, 3 retries and a 1 h maximum record age.
- an **SQS on-failure destination**. It holds metadata for batches that run
  out of retries.
- an **S3 landing bucket** that is:
  - private, with every public-access block set;
  - encrypted with SSE-S3, versioned and TLS-only;
  - lifecycled: `raw/` moves to STANDARD_IA after 30 days, and `quarantine/`
    expires after 90 days.
- a **least-privilege IAM role**. It can read this stream, `PutObject` only to
  the `raw/prices/v1/` and `quarantine/prices/v1/` prefixes, send to this DLQ
  and write this function's logs.

The object layout, idempotency and retry semantics are described in
[docs/P1_AWS_LANDING_LOCALSTACK.md](../../../docs/P1_AWS_LANDING_LOCALSTACK.md).

## Where it runs

**Only on LocalStack, in CI.** The workflow
[`p1-aws-localstack-landing.yml`](../../../.github/workflows/p1-aws-localstack-landing.yml)
works like this:

1. It starts `localstack/localstack:4.12` with the Docker socket mounted, so
   Lambda functions run in real Lambda runtime containers.
2. It copies [`localstack/localstack_override.tf`](localstack/localstack_override.tf)
   into this directory. The file sets every endpoint to `localhost:4566` and
   the credentials to `test`, and a step fails the job if a non-local
   endpoint appears.
3. It runs `terraform fmt -check`, `init`, `validate` and then `apply` with
   [`localstack/ci.tfvars`](localstack/ci.tfvars). Those variables set the
   stream encryption to `NONE` and allow `force_destroy` on the disposable
   bucket.
4. It runs the deployed-Lambda tests and the benchmark, then
   `terraform destroy`.

**Nothing has been applied to a real AWS account.** Before a real plan, you
would need to:

- configure a reviewed remote state backend;
- choose a unique `bucket_name`;
- keep `stream_encryption = "KMS"` and `force_destroy = false`;
- set budget alerts;
- get an explicit cost and deployment approval.

Do not commit `localstack_override.tf` next to `main.tf`.

Indicative cost drivers in a real account: provisioned shard-hours, PUT
payload units, Lambda invocations and GB-seconds, S3 requests and storage, and
SQS requests. None of these have been measured or priced.

## Local run

```bash
docker run -d -p 4566:4566 -v /var/run/docker.sock:/var/run/docker.sock localstack/localstack:4.12
cd infra/terraform/landing
cp localstack/localstack_override.tf .
terraform init && terraform apply -var-file=localstack/ci.tfvars
export AWS_ENDPOINT_URL=http://localhost:4566 AWS_DEFAULT_REGION=eu-west-2
export LANDING_BUCKET=$(terraform output -raw bucket) LANDING_STREAM=$(terraform output -raw stream_name) LANDING_FUNCTION=$(terraform output -raw function_name)
cd ../../../apps/aws_landing && pip install -r requirements-landing.txt
pytest -v && python benchmark_landing.py --events 20000 --e2e-events 3000
```
