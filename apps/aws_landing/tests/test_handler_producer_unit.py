"""Unit tests for the Lambda handler wiring and the Kinesis producer."""

from __future__ import annotations

import json

import handler
import pytest
from lake_reader import decode_object
from landing import RAW_PREFIX, lambda_event_from_records
from producer import (
    MAX_RECORDS_PER_CALL,
    chunk_entries,
    encode_event,
    put_price_events,
)
from synthetic import as_kinesis_records as to_records
from synthetic import make_events


class FakeS3:
    def __init__(self, fail_keys=()):
        self.puts = []
        self.fail_keys = fail_keys

    def put_object(self, **kwargs):
        if any(f in kwargs["Key"] for f in self.fail_keys):
            raise ConnectionError("simulated")
        self.puts.append(kwargs)


@pytest.fixture
def fake_s3(monkeypatch):
    s3 = FakeS3()
    monkeypatch.setattr(handler, "_S3_CLIENT", s3)
    monkeypatch.setenv("LANDING_BUCKET", "landing-bucket")
    return s3


def test_handler_writes_gzip_ndjson_objects(fake_s3):
    events = make_events(12)
    out = handler.lambda_handler(lambda_event_from_records(to_records(events)), None)
    assert out == {"batchItemFailures": []}
    assert {p["Bucket"] for p in fake_s3.puts} == {"landing-bucket"}
    assert all(p["Key"].startswith(RAW_PREFIX) for p in fake_s3.puts)
    assert all(p["ContentEncoding"] == "gzip" for p in fake_s3.puts)
    assert sum(len(decode_object(p["Body"])) for p in fake_s3.puts) == 12


def test_handler_returns_partial_batch_failure(fake_s3):
    fake_s3.fail_keys = ("symbol=SOLUSDT",)
    records = to_records(make_events(12), start_seq=700)
    out = handler.lambda_handler(lambda_event_from_records(records), None)
    sol = [r.sequence_number for r in records if b"SOLUSDT" in r.data]
    assert out == {"batchItemFailures": [{"itemIdentifier": min(sol, key=int)}]}


def test_endpoint_url_prefers_explicit_then_localstack_hostname(monkeypatch):
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("LOCALSTACK_HOSTNAME", raising=False)
    assert handler.endpoint_url() is None
    monkeypatch.setenv("LOCALSTACK_HOSTNAME", "172.17.0.2")
    assert handler.endpoint_url() == "http://172.17.0.2:4566"
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://localstack:4566")
    assert handler.endpoint_url() == "http://localstack:4566"


def test_encode_event_keys_by_source_and_symbol():
    event = make_events(1)[0]
    entry = encode_event(event)
    assert entry["PartitionKey"] == "synthetic:BTCUSDT"
    assert json.loads(entry["Data"]) == event


def test_chunking_respects_record_and_byte_limits():
    entries = [encode_event(e) for e in make_events(1234)]
    chunks = chunk_entries(entries)
    assert [len(c) for c in chunks] == [MAX_RECORDS_PER_CALL, MAX_RECORDS_PER_CALL, 234]
    big = [{"Data": b"x" * 900_000, "PartitionKey": "k"} for _ in range(12)]
    assert all(
        sum(len(e["Data"]) for e in c) <= 5 * 1024 * 1024 for c in chunk_entries(big)
    )


class FlakyKinesis:
    """Throttles every other entry on the first attempt of each call."""

    def __init__(self, permanent=False):
        self.calls = []
        self.accepted = []
        self.permanent = permanent

    def put_records(self, StreamName, Records):
        self.calls.append(len(Records))
        outcomes = []
        failed = 0
        for i, rec in enumerate(Records):
            throttle = self.permanent or (len(self.calls) % 2 == 1 and i % 2 == 0)
            if throttle:
                failed += 1
                outcomes.append({"ErrorCode": "ProvisionedThroughputExceededException"})
            else:
                self.accepted.append(rec)
                outcomes.append(
                    {"SequenceNumber": str(len(self.accepted)), "ShardId": "s"}
                )
        return {"FailedRecordCount": failed, "Records": outcomes}


def test_producer_retries_only_failed_entries():
    kinesis = FlakyKinesis()
    events = make_events(10)
    stats = put_price_events(kinesis, "s", events, sleep=lambda _: None)
    assert len(kinesis.accepted) == 10
    assert sorted(
        json.loads(r["Data"])["event_id"] for r in kinesis.accepted
    ) == sorted(e["event_id"] for e in events)
    assert kinesis.calls == [10, 5]
    assert stats.retried_entries == 5


def test_producer_raises_when_entries_never_succeed():
    with pytest.raises(RuntimeError, match="still failing"):
        put_price_events(
            FlakyKinesis(permanent=True),
            "s",
            make_events(3),
            max_attempts=3,
            sleep=lambda _: None,
        )
