"""Shared fixtures for the Spark streaming tests.

* ``spark``: a local SparkSession with the Kafka connector (skips when PySpark
  or Java are unavailable).
* ``kafka``: helpers for a real broker; only enabled when
  ``SPARK_KAFKA_INTEGRATION=1`` so the suite never pretends a broker exists.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

SPARK_DIR = Path(__file__).resolve().parents[1]
API_DIR = SPARK_DIR.parent / "api"
for path in (SPARK_DIR, API_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# PySpark converts TimestampType to naive datetimes in the *Python process*
# timezone; pin it so collected values are UTC.
os.environ["TZ"] = "UTC"
if hasattr(time, "tzset"):
    time.tzset()


@pytest.fixture(scope="session")
def spark():
    pytest.importorskip("pyspark")
    from price_stream_ohlcv import build_spark_session

    session = build_spark_session("sentinance-streaming-tests", master="local[2]")
    session.sparkContext.setLogLevel("WARN")
    yield session
    session.stop()


class KafkaHelper:
    def __init__(self, bootstrap: str) -> None:
        from confluent_kafka import Producer
        from confluent_kafka.admin import AdminClient

        self.bootstrap = bootstrap
        self.admin = AdminClient({"bootstrap.servers": bootstrap})
        self.producer = Producer(
            {
                "bootstrap.servers": bootstrap,
                "acks": "all",
                "enable.idempotence": True,
                "linger.ms": 5,
            }
        )

    def create_topic(self, partitions: int = 3) -> str:
        from confluent_kafka.admin import NewTopic

        name = f"sentinance.prices.v1.test-{uuid.uuid4().hex[:10]}"
        futures = self.admin.create_topics(
            [NewTopic(name, num_partitions=partitions, replication_factor=1)]
        )
        futures[name].result(timeout=30)
        # Wait until metadata shows every partition with a leader.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            meta = self.admin.list_topics(name, timeout=10).topics.get(name)
            ready = meta is not None and meta.error is None
            if (
                ready
                and len(meta.partitions) == partitions
                and all(p.leader >= 0 for p in meta.partitions.values())
            ):
                return name
            time.sleep(0.2)
        raise TimeoutError(f"topic {name} not ready")

    def publish(self, topic: str, records: list[dict | str | bytes]) -> int:
        errors: list[str] = []

        def on_delivery(err, _msg):
            if err is not None:
                errors.append(str(err))

        for record in records:
            if isinstance(record, dict):
                key = str(record.get("symbol", "")).encode()
                value = json.dumps(record).encode()
            else:
                key = b"poison"
                value = record if isinstance(record, bytes) else record.encode()
            self.producer.produce(topic, key=key, value=value, on_delivery=on_delivery)
            self.producer.poll(0)
        remaining = self.producer.flush(60)
        if remaining or errors:
            raise RuntimeError(f"Kafka delivery failed: {remaining=} {errors[:3]}")
        return len(records)


@pytest.fixture(scope="session")
def kafka() -> Iterator[KafkaHelper]:
    if os.environ.get("SPARK_KAFKA_INTEGRATION") != "1":
        pytest.skip("set SPARK_KAFKA_INTEGRATION=1 with a real broker to run")
    pytest.importorskip("confluent_kafka")
    bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9092")
    yield KafkaHelper(bootstrap)
