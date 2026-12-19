"""Runs in the toolbox pod: publish SYNTHETIC v1 price events to Kafka.

usage: python - RUN_ID COUNT [--repeat N] [--golden PRICE]

Events are labelled as fixtures. --repeat publishes the first N events a second
time with the same IDs, as a retrying producer would.
"""

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime, timedelta

import structlog
from kafka_producer import PriceProducer
from price_event_contract import make_price_v1

SYMBOLS = ("ETHUSDT", "SOLUSDT", "ADAUSDT", "XRPUSDT", "DOTUSDT", "LTCUSDT")


def build(run_id: str, count: int, golden: str | None) -> list[dict]:
    now = datetime.now(UTC)
    if golden:
        rows = [("BTCUSDT", f"{run_id}-golden", now, golden)]
    else:
        rows = [
            (
                SYMBOLS[i % len(SYMBOLS)],
                f"{run_id}-{i}",
                now - timedelta(milliseconds=count - i),
                f"{100 + i % 997}.{i % 100:02d}",
            )
            for i in range(count)
        ]
    return [
        make_price_v1(
            source="kind-smoke",
            event_id=event_id,
            symbol=symbol,
            observed_at=at,
            price=price,
            volume="1.5",
        )
        | {"provenance": {"mode": "fixture"}}
        for symbol, event_id, at, price in rows
    ]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("count", type=int)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--golden")
    args = parser.parse_args()
    events = build(args.run_id, args.count, args.golden)
    producer = PriceProducer()
    await producer.start()
    started = time.perf_counter()
    try:
        for batch_of in (events, events[: args.repeat]):
            for i in range(0, len(batch_of), 200):
                await asyncio.gather(
                    *(producer.send_price_event_v1(e) for e in batch_of[i : i + 200])
                )
    finally:
        await producer.stop()
    print(
        json.dumps(
            {
                "acknowledged": len(events) + min(args.repeat, len(events)),
                "seconds": round(time.perf_counter() - started, 3),
            }
        )
    )


structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(50)
)  # stdout carries only the result
asyncio.run(main())
