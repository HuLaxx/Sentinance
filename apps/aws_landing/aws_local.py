"""boto3 helpers for LocalStack-backed tests and the benchmark (never real AWS).

``clients()`` refuses to run without an explicit ``AWS_ENDPOINT_URL`` that
points at localhost. This guard makes it hard to point the tests or the
benchmark at a real account by accident.
"""

from __future__ import annotations

import os
import time
from typing import Any
from urllib.parse import urlparse

from landing import KinesisRecord, records_from_get_records

REGION = os.environ.get("AWS_DEFAULT_REGION", "eu-west-2")
LOCAL_HOSTS = {"localhost", "127.0.0.1", "localstack", "localhost.localstack.cloud"}


def local_endpoint() -> str | None:
    endpoint = os.environ.get("AWS_ENDPOINT_URL")
    if not endpoint:
        return None
    host = urlparse(endpoint).hostname or ""
    if host not in LOCAL_HOSTS:
        raise RuntimeError(f"Refusing non-local AWS endpoint {endpoint!r}")
    return endpoint


def clients() -> dict[str, Any]:
    import boto3
    from botocore.config import Config

    endpoint = local_endpoint()
    if endpoint is None:
        raise RuntimeError("AWS_ENDPOINT_URL (LocalStack) is not set")
    session = boto3.session.Session(
        aws_access_key_id="test", aws_secret_access_key="test", region_name=REGION
    )
    config = Config(
        retries={"max_attempts": 5, "mode": "standard"},
        s3={"addressing_style": "path"},
    )
    return {
        name: session.client(name, endpoint_url=endpoint, config=config)
        for name in ("s3", "kinesis", "lambda", "sqs")
    }


def create_bucket(s3: Any, bucket: str) -> None:
    s3.create_bucket(
        Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": REGION}
    )


def create_stream(kinesis: Any, stream: str, shards: int = 1) -> None:
    kinesis.create_stream(StreamName=stream, ShardCount=shards)
    kinesis.get_waiter("stream_exists").wait(
        StreamName=stream, WaiterConfig={"Delay": 1, "MaxAttempts": 60}
    )


def read_stream(
    kinesis: Any, stream: str, expected: int, *, timeout: float = 60.0
) -> dict[str, list[KinesisRecord]]:
    """Read every shard from TRIM_HORIZON until ``expected`` records are seen."""
    shards = [s["ShardId"] for s in kinesis.list_shards(StreamName=stream)["Shards"]]
    iterators = {
        shard: kinesis.get_shard_iterator(
            StreamName=stream, ShardId=shard, ShardIteratorType="TRIM_HORIZON"
        )["ShardIterator"]
        for shard in shards
    }
    out: dict[str, list[KinesisRecord]] = {shard: [] for shard in shards}
    deadline = time.monotonic() + timeout
    while sum(len(v) for v in out.values()) < expected:
        if time.monotonic() > deadline:
            got = sum(len(v) for v in out.values())
            raise TimeoutError(f"read {got} of {expected} Kinesis records")
        progressed = False
        for shard in shards:
            response = kinesis.get_records(ShardIterator=iterators[shard], Limit=10_000)
            iterators[shard] = response["NextShardIterator"]
            records = records_from_get_records(response, shard)
            out[shard].extend(records)
            progressed = progressed or bool(records)
        if not progressed:
            time.sleep(0.2)
    return out


def s3_put(s3: Any, bucket: str):
    def put(key: str, body: bytes, metadata: dict[str, str]) -> None:
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            ContentType="application/x-ndjson",
            ContentEncoding="gzip",
            Metadata=dict(metadata),
        )

    return put


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = q / 100 * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)
