"""The Terraform-deployed stack on LocalStack: Kinesis → ESM → Lambda → S3.

``infra/terraform/landing`` is applied to LocalStack first. The Lambda runs
the real zip in a Lambda container, which LocalStack starts through the
Docker socket, and the event source mapping invokes it.
"""

from __future__ import annotations

import time
import uuid

import pytest
from lake_reader import read_quarantine, read_raw, reconcile
from producer import put_price_events
from synthetic import make_events, poison_payloads

pytestmark = pytest.mark.e2e

TIMEOUT_S = 240


def wait_for_landing(s3, bucket, events, run_id):
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        landed = [
            (k, r) for k, r in read_raw(s3, bucket) if r["event_id"].startswith(run_id)
        ]
        rec = reconcile(events, landed)
        if not rec.missing or time.monotonic() > deadline:
            return rec
        time.sleep(2)


def test_deployed_lambda_lands_the_stream_in_s3(deployed):
    aws, bucket = deployed["clients"], deployed["bucket"]
    run_id = f"e2e-{uuid.uuid4().hex[:8]}"
    events = make_events(1500, run_id=run_id)
    q_before = len(read_quarantine(aws["s3"], bucket))
    put_price_events(aws["kinesis"], deployed["stream"], events)
    for payload in poison_payloads():
        aws["kinesis"].put_record(
            StreamName=deployed["stream"], Data=payload, PartitionKey="poison"
        )
    rec = wait_for_landing(aws["s3"], bucket, events, run_id)
    assert rec.ok, rec.as_dict()
    assert rec.unique_landed == 1500
    deadline = time.monotonic() + 60
    while len(read_quarantine(aws["s3"], bucket)) - q_before < len(poison_payloads()):
        assert time.monotonic() < deadline, "poison records never reached quarantine"
        time.sleep(2)


def test_event_source_mapping_is_configured_for_safe_retries(deployed):
    lam = deployed["clients"]["lambda"]
    fn = lam.get_function(FunctionName=deployed["function"])["Configuration"]
    assert fn["Runtime"] == "python3.12"
    assert fn["Handler"] == "handler.lambda_handler"
    assert fn["Environment"]["Variables"]["LANDING_BUCKET"] == deployed["bucket"]
    (mapping,) = lam.list_event_source_mappings(FunctionName=deployed["function"])[
        "EventSourceMappings"
    ]
    assert mapping["State"] in {"Enabled", "Creating", "Enabling"}
    assert mapping["FunctionResponseTypes"] == ["ReportBatchItemFailures"]
    assert mapping["BisectBatchOnFunctionError"] is True
    assert mapping["MaximumRetryAttempts"] == 3
    assert mapping["DestinationConfig"]["OnFailure"]["Destination"].startswith(
        "arn:aws:sqs:"
    )


def test_landing_bucket_is_private_encrypted_and_versioned(deployed):
    s3, bucket = deployed["clients"]["s3"], deployed["bucket"]
    assert s3.get_bucket_versioning(Bucket=bucket)["Status"] == "Enabled"
    rules = s3.get_bucket_encryption(Bucket=bucket)["ServerSideEncryptionConfiguration"]
    algo = rules["Rules"][0]["ApplyServerSideEncryptionByDefault"]["SSEAlgorithm"]
    assert algo == "AES256"
    block = s3.get_public_access_block(Bucket=bucket)["PublicAccessBlockConfiguration"]
    assert all(block.values())
    lifecycle = s3.get_bucket_lifecycle_configuration(Bucket=bucket)["Rules"]
    ids = {r["ID"] for r in lifecycle}
    assert {"raw-to-infrequent-access", "expire-quarantine"} <= ids
