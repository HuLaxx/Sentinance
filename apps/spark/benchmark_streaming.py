"""Throughput benchmark for the Kafka -> Spark OHLCV streaming job.

Publishes N SYNTHETIC price events (``make_price_v1`` envelopes) to a fresh
topic on a real broker, runs the streaming pipeline from an empty checkpoint
and reports throughput and micro-batch latency from Spark's own query
progress. It also reconciles every emitted bar against the pure-Python
reference model, so a fast-but-wrong run fails instead of producing a number.

Numbers depend on the machine; the report records the conditions (CPU count,
Spark/Java versions, partitions, batch cap) next to every figure.

    python benchmark_streaming.py --events 100000 --report-dir ./bench
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "api")]

from price_event_contract import make_price_v1

from ohlcv_reference import Tick, reference_bars, watermark_after

T0 = datetime(2026, 11, 16, 0, 0, tzinfo=UTC)


def synthetic_ticks(n: int, symbols: int, spacing_ms: int) -> list[Tick]:
    names = [f"SYN{i:02d}USDT" for i in range(symbols)]
    ticks = []
    for i in range(n):
        price = Decimal(100 + (i * 7919) % 5000) / Decimal(100)
        ticks.append(
            Tick(
                source="bench_synthetic",
                event_id=f"bench-{i}",
                symbol=names[i % symbols],
                observed_at=T0 + timedelta(milliseconds=i * spacing_ms),
                price=price,
                volume=Decimal(1 + i % 5),
            )
        )
    return ticks


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def publish(
    bootstrap: str,
    topic: str,
    partitions: int,
    payloads: list[bytes],
    keys: list[bytes | None],
) -> float:
    from confluent_kafka import Producer
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": bootstrap})
    admin.create_topics([NewTopic(topic, partitions, 1)])[topic].result(timeout=30)
    producer = Producer(
        {
            "bootstrap.servers": bootstrap,
            "acks": "all",
            "enable.idempotence": True,
            "linger.ms": 20,
            "batch.num.messages": 10000,
        }
    )
    errors: list[str] = []

    def on_delivery(err, _msg):
        if err is not None:
            errors.append(str(err))

    started = time.perf_counter()
    for i, (key, value) in enumerate(zip(keys, payloads, strict=True)):
        while True:
            try:
                producer.produce(topic, key=key, value=value, on_delivery=on_delivery)
                break
            except BufferError:
                producer.poll(0.05)
        if i % 5000 == 0:
            producer.poll(0)
    if producer.flush(120) or errors:
        raise RuntimeError(f"Kafka delivery failed: {errors[:3]}")
    return time.perf_counter() - started


def run(args: argparse.Namespace) -> dict:
    from pyspark.errors import AnalysisException

    from price_stream_ohlcv import (
        SPARK_VERSION,
        StreamConfig,
        build_spark_session,
        late_rows_dropped,
        start_pipeline,
    )

    ticks = synthetic_ticks(args.events, args.symbols, args.spacing_ms)
    last = ticks[-1].observed_at
    flush = [
        Tick(
            "bench_synthetic",
            f"flush-{s}",
            s,
            last + timedelta(minutes=10),
            Decimal(1),
            Decimal(1),
        )
        for s in sorted({t.symbol for t in ticks})
    ]
    payloads = [
        json.dumps(
            make_price_v1(
                source=t.source,
                event_id=t.event_id,
                symbol=t.symbol,
                observed_at=t.observed_at,
                price=t.price,
                volume=t.volume,
            )
        ).encode()
        for t in ticks + flush
    ]
    topic = f"sentinance.prices.v1.bench-{uuid.uuid4().hex[:8]}"
    # Production keys price events by "source:symbol" (apps/api/kafka_producer.py),
    # so every partition carries an interleaved, time-ordered stream. The
    # skew demo publishes unkeyed: librdkafka's sticky partitioner then puts
    # long contiguous time ranges on one partition at a time.
    if args.unkeyed_skew_demo:
        keys: list[bytes | None] = [None] * len(payloads)
    else:
        keys = [f"{t.source}:{t.symbol}".encode() for t in ticks + flush]
    publish_s = publish(args.bootstrap_servers, topic, args.partitions, payloads, keys)

    work = Path(tempfile.mkdtemp(prefix="sentinance-bench-"))
    cfg = StreamConfig(
        bootstrap_servers=args.bootstrap_servers,
        topic=topic,
        output_path=str(work / "bars"),
        quarantine_path=str(work / "quarantine"),
        checkpoint_path=str(work / "checkpoint"),
        max_offsets_per_trigger=args.max_offsets_per_trigger,
        processing_time=None,  # next micro-batch starts as soon as one ends
        query_name="sentinance_ohlcv_bench",
    )
    spark = build_spark_session(
        "sentinance-streaming-bench", shuffle_partitions=args.shuffle_partitions
    )
    spark.sparkContext.setLogLevel("WARN")
    closed_before = watermark_after(ticks + flush, timedelta(minutes=2))
    expected = reference_bars(ticks, closed_before=closed_before)

    started = time.perf_counter()
    bars_q, quarantine_q = start_pipeline(spark, cfg)
    try:
        bars_q.processAllAvailable()
        processed_s = time.perf_counter() - started
        rows: list = []
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            try:
                rows = spark.read.parquet(cfg.output_path).collect()
            except AnalysisException:  # nothing committed yet
                rows = []
            if len(rows) >= len(expected):
                break
            time.sleep(0.5)
        finalised_s = time.perf_counter() - started
        progress = list(bars_q.recentProgress)
        dropped = late_rows_dropped(bars_q)
    finally:
        bars_q.stop()
        quarantine_q.stop()

    data_batches = [p for p in progress if p.get("numInputRows", 0) > 0]
    batch_ms = [float(p["durationMs"]["triggerExecution"]) for p in data_batches]
    input_rows = sum(int(p["numInputRows"]) for p in data_batches)
    busy_s = sum(batch_ms) / 1000
    steady = batch_ms[1:] or batch_ms
    steady_rows = sum(int(p["numInputRows"]) for p in data_batches[1:]) or input_rows

    def key(symbol, start, o, h, low, c, v, n):
        return (
            symbol,
            start.replace(tzinfo=None),
            Decimal(o),
            Decimal(h),
            Decimal(low),
            Decimal(c),
            Decimal(v),
            int(n),
        )

    got = sorted(
        key(
            r["symbol"],
            r["window_start"],
            r["open"],
            r["high"],
            r["low"],
            r["close"],
            r["volume"],
            r["tick_count"],
        )
        for r in rows
    )
    want = sorted(
        key(
            b.symbol,
            b.window_start,
            b.open,
            b.high,
            b.low,
            b.close,
            b.volume,
            b.tick_count,
        )
        for b in expected
    )
    reconciled = got == want

    java = spark._jvm.System.getProperty("java.version")
    spark.stop()
    shutil.rmtree(work, ignore_errors=True)

    return {
        "label": (
            "SYNTHETIC events; local Spark on a single machine; not a production measurement"
            + (
                " | DIAGNOSTIC: unkeyed partition-skew demo"
                if args.unkeyed_skew_demo
                else ""
            )
        ),
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "conditions": {
            "events": args.events,
            "kafka_keys": "none (sticky partitioner)"
            if args.unkeyed_skew_demo
            else "source:symbol",
            "flush_events": len(flush),
            "symbols": args.symbols,
            "kafka_partitions": args.partitions,
            "max_offsets_per_trigger": args.max_offsets_per_trigger,
            "spark_master": "local[*]",
            "shuffle_partitions": args.shuffle_partitions,
            "state_store": "RocksDB",
            "window": cfg.window,
            "watermark": cfg.watermark,
            "spark_version": SPARK_VERSION,
            "java_version": java,
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "concurrent_queries": "bars + quarantine",
        },
        "results": {
            "kafka_publish_seconds": round(publish_s, 3),
            "kafka_publish_events_per_second": round(len(payloads) / publish_s),
            "input_rows_processed": input_rows,
            "wall_seconds_to_process_all": round(processed_s, 3),
            "wall_events_per_second_incl_startup": round(input_rows / processed_s),
            "busy_events_per_second": round(input_rows / busy_s) if busy_s else None,
            "steady_state_events_per_second": (
                round(steady_rows / (sum(steady) / 1000)) if sum(steady) else None
            ),
            "data_micro_batches": len(data_batches),
            "batch_latency_ms_p50": round(percentile(batch_ms, 0.5), 1),
            "batch_latency_ms_p95": round(percentile(batch_ms, 0.95), 1),
            "batch_latency_ms_max": round(max(batch_ms), 1) if batch_ms else None,
            "batch_latency_ms_mean": round(statistics.fmean(batch_ms), 1)
            if batch_ms
            else None,
            "wall_seconds_until_bars_finalised": round(finalised_s, 3),
            "bars_emitted": len(rows),
            "bars_expected": len(expected),
            "rows_dropped_by_watermark": dropped,
            "reconciled_with_reference_model": reconciled,
        },
    }


def to_markdown(report: dict) -> str:
    c, r = report["conditions"], report["results"]
    lines = [
        f"**{report['label']}**",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Events processed | {r['input_rows_processed']:,} ({c['events']:,} + {c['flush_events']} flush) |",
        f"| Micro-batches with data | {r['data_micro_batches']} (cap {c['max_offsets_per_trigger']:,} offsets/trigger) |",
        f"| Wall time to process all (incl. query start) | {r['wall_seconds_to_process_all']} s |",
        f"| Throughput incl. startup | {r['wall_events_per_second_incl_startup']:,} events/s |",
        f"| Steady-state throughput (excl. first batch) | {r['steady_state_events_per_second']:,} events/s |",
        f"| Micro-batch latency p50 / p95 / max | {r['batch_latency_ms_p50']} / {r['batch_latency_ms_p95']} / {r['batch_latency_ms_max']} ms |",
        f"| Bars emitted / expected | {r['bars_emitted']} / {r['bars_expected']} |",
        f"| Rows dropped by watermark | {r['rows_dropped_by_watermark']:,} |",
        f"| Reconciled with reference model | {r['reconciled_with_reference_model']} |",
        f"| Wall time until all bars finalised | {r['wall_seconds_until_bars_finalised']} s |",
        f"| Kafka publish rate (acks=all, idempotent) | {r['kafka_publish_events_per_second']:,} events/s |",
        "",
        (
            f"Conditions: Spark {c['spark_version']} `{c['spark_master']}`, Java {c['java_version']}, "
            f"{c['cpu_count']} CPUs, {c['kafka_partitions']} Kafka partitions (keys: {c['kafka_keys']}), "
            f"{c['shuffle_partitions']} shuffle "
            f"partitions, {c['state_store']} state store, {c['symbols']} symbols, window {c['window']}, "
            f"watermark {c['watermark']}, queries: {c['concurrent_queries']}. Platform: {c['platform']}."
        ),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--bootstrap-servers",
        default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9092"),
    )
    p.add_argument("--events", type=int, default=100_000)
    p.add_argument("--symbols", type=int, default=10)
    p.add_argument(
        "--spacing-ms", type=int, default=10, help="event-time gap between ticks"
    )
    p.add_argument("--partitions", type=int, default=3)
    p.add_argument("--shuffle-partitions", type=int, default=4)
    p.add_argument("--max-offsets-per-trigger", type=int, default=20_000)
    p.add_argument("--report-dir", default=".")
    p.add_argument(
        "--unkeyed-skew-demo",
        action="store_true",
        help="Diagnostic: publish without keys to show watermark drops caused by "
        "partition event-time skew. Never fails on reconciliation.",
    )
    args = p.parse_args(argv)

    report = run(args)
    out = Path(args.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = "streaming-skew-demo" if args.unkeyed_skew_demo else "streaming-benchmark"
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2))
    md = to_markdown(report)
    (out / f"{stem}.md").write_text(md + "\n")
    print(md)
    if args.unkeyed_skew_demo:
        return 0
    r = report["results"]
    ok = (
        r["reconciled_with_reference_model"]
        and r["rows_dropped_by_watermark"] == 0
        and r["input_rows_processed"]
        == args.events + report["conditions"]["flush_events"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
