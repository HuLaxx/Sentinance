# P1 AWS landing: Kinesis → Lambda → S3, deployed by Terraform to LocalStack

**What this proves:** price events published to a Kinesis stream reach S3
through a real Lambda function. An event source mapping invokes the
function, and every resource (stream, function, mapping, bucket, IAM role and
DLQ) is created by Terraform. The data that lands is contract-checked,
partitioned by event time, idempotent on replay and reconciled exactly
against what was published. All of this runs in CI on **LocalStack**, with no
AWS account and no cost.

**What it does not prove:** AWS performance, AWS IAM enforcement (LocalStack
does not enforce IAM by default) or KMS stream encryption (CI sets it to
`NONE`). Nothing has been applied to a real account.

## Architecture

```
producer.py ──PutRecords (key = source:symbol)──▶ Kinesis  sentinance-landing-prices-v1  (2 shards)
                                                     │  event source mapping:
                                                     │  batch 100, window 1 s, TRIM_HORIZON,
                                                     │  ReportBatchItemFailures, bisect, 3 retries, max age 1 h
                                                     ▼
                                     Lambda sentinance-landing-writer (python3.12, handler.py + landing.py)
                                         │ valid                          │ contract failure      │ retries exhausted
                                         ▼                                ▼                       ▼
     s3://…/raw/prices/v1/dt=/hour=/symbol=/part-<sha>.ndjson.gz   s3://…/quarantine/…    SQS on-failure DLQ
```

| Piece | File |
| --- | --- |
| Landing logic (pure Python, no SDK) | [`apps/aws_landing/landing.py`](../apps/aws_landing/landing.py) |
| Lambda entry point | [`apps/aws_landing/handler.py`](../apps/aws_landing/handler.py) |
| Kinesis producer | [`apps/aws_landing/producer.py`](../apps/aws_landing/producer.py) |
| Reader and reconciliation | [`apps/aws_landing/lake_reader.py`](../apps/aws_landing/lake_reader.py) |
| Terraform root | [`infra/terraform/landing`](../infra/terraform/landing) |
| Tests | [`apps/aws_landing/tests`](../apps/aws_landing/tests) |
| Benchmark | [`apps/aws_landing/benchmark_landing.py`](../apps/aws_landing/benchmark_landing.py) |
| CI | [`.github/workflows/p1-aws-localstack-landing.yml`](../.github/workflows/p1-aws-localstack-landing.yml) |

## Design decisions

- **One contract.** The Lambda zip includes the same
  [`price_event_contract.py`](../apps/api/price_event_contract.py) that the
  Kafka → Postgres and Spark paths enforce. A record that fails it is
  quarantined with its reason and its original bytes (base64), so it can be
  replayed after a contract fix. Poison records never fail the batch, so they
  cannot block a shard.
- **Event-time partitions.** Rows are partitioned by the UTC hour of their
  own `observed_at` timestamp, not by arrival time. Late data therefore lands
  in the hour it belongs to. A `+02:00` timestamp is normalised to UTC before
  partitioning, and a test covers this.
- **Idempotent writes without a lock table.** Each object key is a SHA-256
  hash of the sorted event identities it contains, and the body is gzip NDJSON
  with `mtime=0`. Replaying the same batch rewrites the same keys with
  identical bytes; a test checks that the ETags do not change on real S3. A
  replay with a different batch composition, after a bisect or a partial
  retry, can write an event into a second object. The landing zone is
  therefore **at-least-once**, and readers de-duplicate on
  `(source, symbol, event_id)`. `lake_reader.reconcile` does exactly that.
- **No silent data loss on write errors.** If an S3 `PutObject` fails, the
  handler returns `batchItemFailures` with the **lowest sequence number per
  shard** that did not land. Lambda resumes the shard from there. Objects that
  already landed are rewritten idempotently or de-duplicated by readers. When
  retries run out, the mapping sends the batch metadata to the SQS DLQ.
- **Ordering.** The producer keys records by `source:symbol`, like the Kafka
  producer. Each instrument therefore stays on one shard, in order, and a
  test checks this on the real Kinesis API.
- **Producer back-pressure.** `PutRecords` can partially fail, for example on
  `ProvisionedThroughputExceededException`. Only the failed entries are
  retried, with exponential backoff, and the producer raises if any entry is
  still failing after 8 attempts. Calls are split to respect the 500-record
  and 5 MiB limits.
- **Least privilege.** The function role can read only this stream,
  `PutObject` only to the two landing prefixes, send only to this DLQ and
  write only its own logs. The bucket is private, versioned, SSE-S3
  encrypted, TLS-only and lifecycled.
- **No accidental real-AWS calls.** The test and benchmark helper
  ([`aws_local.py`](../apps/aws_landing/aws_local.py)) refuses any
  `AWS_ENDPOINT_URL` that is not localhost. CI fails the job if the Terraform
  override file contains a non-local endpoint.

## Tests

| Suite | What it covers | Needs |
| --- | --- | --- |
| [`test_landing_unit.py`](../apps/aws_landing/tests/test_landing_unit.py) | Parsing of the Lambda event and GetRecords shapes; partitions across hour and day boundaries; UTC normalisation; content addressing and byte determinism; replay idempotency; in-batch duplicates; five poison types with reasons; per-shard failure reporting and retry; detection of missing, mismatched and misplaced rows | nothing |
| [`test_handler_producer_unit.py`](../apps/aws_landing/tests/test_handler_producer_unit.py) | Handler writes and partial-failure response; endpoint resolution; producer chunking limits; retry of failed entries only; giving up after the maximum attempts | nothing |
| [`test_localstack_integration.py`](../apps/aws_landing/tests/test_localstack_integration.py) | Real Kinesis and S3 APIs, with the handler run in-process exactly as the event source mapping batches it: 2,000 events land exactly once; per-key ordering within a shard; ETags unchanged on replay; poison quarantined; a simulated S3 outage on one partition followed by a retry from the reported sequence number | LocalStack |
| [`test_lambda_e2e.py`](../apps/aws_landing/tests/test_lambda_e2e.py) | The **Terraform-deployed** Lambda invoked by the event source mapping: 1,500 events and 5 poison records land and reconcile; the mapping configuration (ReportBatchItemFailures, bisect, retries, DLQ); the bucket's versioning, encryption, public-access block and lifecycle | LocalStack and `terraform apply` |

CI sets `REQUIRE_LOCALSTACK=1`. Without an emulator, the LocalStack tests then
**fail** rather than skip.

## Results

CI run [48872702546](https://github.com/HuLaxx/Sentinance/actions/runs/48872702546)
on commit `1624d95` (PR #48). Environment: `ubuntu-latest` with 4 vCPU,
Python 3.12.16, LocalStack 4.12, Terraform 1.10.5 and AWS provider 5.x. The
events are **synthetic** ([`synthetic.py`](../apps/aws_landing/synthetic.py)).

- **Tests:**
  - Unit plus LocalStack integration: 29 passed, 0 failed, 0 skipped. Line
    coverage was 94.7%: `landing.py` 99%, `producer.py` 98%,
    `lake_reader.py` 96% and `handler.py` 87%.
  - Deployed-Lambda e2e: 3 passed, 0 failed.
- **Terraform:** `fmt -check`, `validate` and `apply` succeeded against
  LocalStack, and `destroy` ran afterwards.

**Phase 1: real Kinesis and S3 APIs, handler in-process** (20,000 events, 2
shards, batches of 100)

| Metric | Value |
| --- | ---: |
| GetRecords read-back | 7,021 events/s |
| Handler → S3 landing | 7,017 events/s (~200 batches of ≤100, 400 objects) |
| Batch latency p50 / p95 / p99 | 12.7 / 20.6 / 24.7 ms |
| Producer PutRecords | 319 events/s (40 calls, 0 retried entries) |
| Reconciliation | 20,000 / 20,000 unique, 0 missing, 0 mismatched, 0 misplaced, 0 duplicates |

**Phase 2: Terraform-deployed Lambda via the event source mapping** (3,000
events)

| Metric | Value |
| --- | ---: |
| Publish (PutRecords) | 2.67 s |
| First object visible in S3 | 2.8 s |
| All 3,000 events landed and reconciled | 37.1 s (1 s polling) |
| End-to-end rate | 81 events/s |
| Reconciliation | 3,000 / 3,000 unique, 0 missing, 0 mismatched |

**Reading the numbers**

- These figures come from an emulator on a shared CI runner. They are not AWS
  figures, and they should not be compared with AWS quotas.
- The deployed-Lambda end-to-end time is dominated by LocalStack starting
  Lambda containers and polling the event source mapping. It is not the cost
  of the handler code. The handler alone lands about 7,000 events/s in-process
  against the same S3 API.
- The Phase 1 producer rate (319 events/s) is far below the Phase 2 publish
  rate (3,000 events in 2.67 s, about 1,100 events/s) on the same emulator.
  The emulator's `PutRecords` latency, not the producer, is the bottleneck
  here. It was not investigated further, and no producer throughput claim is
  made from this run.
- What the run does establish is **correctness under real APIs**:
  - exact reconciliation;
  - idempotent replay;
  - quarantine;
  - retry from the reported sequence number;
  - a Lambda deployed by Terraform and invoked by the event source mapping
    that lands every event.

## Limits and next steps

- Glue and Athena are not part of LocalStack's community image, so querying
  the landing zone with Athena is not tested here. The separate
  [`infra/terraform/analytics`](../infra/terraform/analytics) root remains
  offline-validated only.
- The format is gzip NDJSON, the usual raw-zone format, for example for
  Firehose. A compaction job to Parquet, de-duplicated on event identity, is
  a natural next step. The existing [Parquet lake](P1_PARQUET_LAKE.md) and
  [Spark job](P1_SPARK_STREAMING_OHLCV.md) are candidates for it.
- Kinesis is not yet fed by the live market source worker. The producer is
  used by the tests and the benchmark.
