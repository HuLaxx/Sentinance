"""Deterministic SYNTHETIC price events for tests and the landing benchmark.

The values are generated, not market data. Every envelope goes through
``make_price_v1``, so it satisfies the production contract.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta
from typing import Any

from landing import KinesisRecord
from price_event_contract import make_price_v1

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
BASE_PRICES = {
    "BTCUSDT": 90_000.0,
    "ETHUSDT": 3_100.0,
    "SOLUSDT": 140.0,
    "BNBUSDT": 610.0,
}


def make_events(
    n: int,
    *,
    seed: int = 7,
    start: datetime = datetime(2026, 12, 1, 22, 30, tzinfo=UTC),
    spacing_ms: int = 250,
    source: str = "synthetic",
    run_id: str = "run",
) -> list[dict[str, Any]]:
    """``n`` events spread over symbols and time, crossing hour and day boundaries."""
    rng = random.Random(seed)
    prices = dict(BASE_PRICES)
    out: list[dict[str, Any]] = []
    for i in range(n):
        symbol = SYMBOLS[i % len(SYMBOLS)]
        prices[symbol] *= 1 + rng.gauss(0, 0.0004)
        observed = start + timedelta(milliseconds=i * spacing_ms)
        out.append(
            make_price_v1(
                source=source,
                event_id=f"{run_id}-{i:08d}",
                symbol=symbol,
                observed_at=observed,
                price=f"{prices[symbol]:.2f}",
                volume=f"{rng.uniform(0.001, 3):.6f}",
            )
        )
    return out


def poison_payloads() -> list[bytes]:
    """Records that the contract must quarantine, each for a different reason."""
    good = make_price_v1(
        source="synthetic",
        event_id="poison-template",
        symbol="BTCUSDT",
        observed_at=datetime(2026, 12, 1, 23, 0, tzinfo=UTC),
        price="1.00",
    )
    naive_ts = dict(good, event_id="poison-naive", timestamp="2026-12-01T23:00:00")
    negative = dict(
        good, event_id="poison-negative", data={"price": "-5", "volume": "1"}
    )
    bad_version = dict(good, event_id="poison-version", schema_version=2)
    return [
        b"\xff\xfe not utf-8 json",
        b'{"type": "price_update", "truncated": ',
        json.dumps(naive_ts).encode(),
        json.dumps(negative).encode(),
        json.dumps(bad_version).encode(),
    ]


def as_kinesis_records(
    payloads: list[dict[str, Any] | bytes],
    *,
    shard: str = "shardId-000000000000",
    start_seq: int = 1000,
    arrived_at: datetime = datetime(2026, 12, 2, 0, 0, 5, tzinfo=UTC),
) -> list[KinesisRecord]:
    """Wrap payloads as Kinesis records with increasing sequence numbers."""
    out = []
    for i, p in enumerate(payloads):
        data = p if isinstance(p, bytes) else json.dumps(p).encode()
        key = f"{p['source']}:{p['symbol']}" if isinstance(p, dict) else "poison"
        out.append(
            KinesisRecord(
                shard_id=shard,
                sequence_number=str(start_seq + i),
                partition_key=key,
                data=data,
                arrived_at=arrived_at,
            )
        )
    return out
