"""Real Kinesis + S3 APIs on LocalStack, with the handler logic run in-process.

These tests do what the Lambda event source mapping does: read each shard
from TRIM_HORIZON in batches of 100, call ``process_batch`` and write to a
real S3 API. The deployed-Lambda path is covered in ``test_lambda_e2e.py``.
"""

from __future__ import annotations

import pytest
from aws_local import create_bucket, create_stream, read_stream, s3_put
from lake_reader import read_quarantine, read_raw, reconcile
from landing import process_batch
from producer import put_price_events
from synthetic import make_events, poison_payloads

pytestmark = pytest.mark.localstack

BATCH = 100


def land_all(records_by_shard, put):
    results = []
    for records in records_by_shard.values():
        for i in range(0, len(records), BATCH):
            results.append(process_batch(records[i : i + BATCH], put))
    return results


@pytest.fixture
def stack(aws, names):
    create_bucket(aws["s3"], names["bucket"])
    create_stream(aws["kinesis"], names["stream"], shards=2)
    return aws, names["bucket"], names["stream"]


def test_kinesis_to_s3_lands_every_event_once(stack):
    aws, bucket, stream = stack
    events = make_events(2000, run_id="it-all")
    stats = put_price_events(aws["kinesis"], stream, events)
    assert stats.records == 2000
    by_shard = read_stream(aws["kinesis"], stream, 2000)
    results = land_all(by_shard, s3_put(aws["s3"], bucket))
    assert all(r.batch_item_failures == [] for r in results)
    rec = reconcile(events, read_raw(aws["s3"], bucket))
    assert rec.ok, rec.as_dict()
    assert rec.unique_landed == 2000 and rec.duplicates == 0
    key = next(k for k, _ in read_raw(aws["s3"], bucket))
    head = aws["s3"].head_object(Bucket=bucket, Key=key)
    assert head["ContentEncoding"] == "gzip"
    assert head["Metadata"]["landing-format-version"] == "1"


def test_records_with_one_key_stay_ordered_within_a_shard(stack):
    aws, _, stream = stack
    events = make_events(400, run_id="it-order")
    put_price_events(aws["kinesis"], stream, events)
    by_shard = read_stream(aws["kinesis"], stream, 400)
    for records in by_shard.values():
        last: dict[str, str] = {}
        for r in records:
            assert r.partition_key.startswith("synthetic:")
            seen = last.get(r.partition_key)
            event_id = r.data.split(b'"event_id":"')[1].split(b'"')[0].decode()
            assert seen is None or event_id > seen
            last[r.partition_key] = event_id
    # Each partition key maps to exactly one shard.
    owners = {r.partition_key: shard for shard, recs in by_shard.items() for r in recs}
    for shard, recs in by_shard.items():
        assert all(owners[r.partition_key] == shard for r in recs)


def test_replaying_every_batch_is_idempotent_in_s3(stack):
    aws, bucket, stream = stack
    events = make_events(600, run_id="it-replay")
    put_price_events(aws["kinesis"], stream, events)
    by_shard = read_stream(aws["kinesis"], stream, 600)
    put = s3_put(aws["s3"], bucket)
    land_all(by_shard, put)

    def etags():
        pages = aws["s3"].get_paginator("list_objects_v2").paginate(Bucket=bucket)
        return {o["Key"]: o["ETag"] for p in pages for o in p.get("Contents", [])}

    before = etags()
    land_all(by_shard, put)
    assert etags() == before
    assert reconcile(events, read_raw(aws["s3"], bucket)).duplicates == 0


def test_poison_records_are_quarantined_not_retried(stack):
    aws, bucket, stream = stack
    events = make_events(50, run_id="it-poison")
    put_price_events(aws["kinesis"], stream, events)
    for payload in poison_payloads():
        aws["kinesis"].put_record(
            StreamName=stream, Data=payload, PartitionKey="poison"
        )
    by_shard = read_stream(aws["kinesis"], stream, 50 + len(poison_payloads()))
    results = land_all(by_shard, s3_put(aws["s3"], bucket))
    assert all(r.batch_item_failures == [] for r in results)
    assert sum(r.quarantined for r in results) == len(poison_payloads())
    quarantined = read_quarantine(aws["s3"], bucket)
    assert len(quarantined) == len(poison_payloads())
    assert all(row["reason"] for _, row in quarantined)
    assert reconcile(events, read_raw(aws["s3"], bucket)).ok


def test_partial_s3_failure_retries_from_reported_sequence(stack):
    aws, bucket, stream = stack
    events = make_events(300, run_id="it-partial")
    put_price_events(aws["kinesis"], stream, events)
    by_shard = read_stream(aws["kinesis"], stream, 300)
    real_put = s3_put(aws["s3"], bucket)
    failing = {"on": True}

    def flaky_put(key, body, metadata):
        if failing["on"] and "symbol=ETHUSDT" in key:
            raise ConnectionError("simulated S3 outage for one partition")
        real_put(key, body, metadata)

    retried = 0
    for records in by_shard.values():
        for i in range(0, len(records), BATCH):
            batch = records[i : i + BATCH]
            failing["on"] = True
            result = process_batch(batch, flaky_put)
            failing["on"] = False
            for failure in result.batch_item_failures:
                # Lambda replays the shard from the reported record onwards.
                start = int(failure["itemIdentifier"])
                replay = [r for r in batch if int(r.sequence_number) >= start]
                retried += len(replay)
                assert process_batch(replay, flaky_put).batch_item_failures == []
    assert retried > 0
    rec = reconcile(events, read_raw(aws["s3"], bucket))
    assert rec.ok, rec.as_dict()
    assert rec.unique_landed == 300
