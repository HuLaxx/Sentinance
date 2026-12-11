"""Reconciled landing benchmark on LocalStack, using SYNTHETIC events.

Phase 1 (in-process): PutRecords → GetRecords → ``process_batch`` (batches of
100, as the event source mapping delivers them) → S3 PUT. It measures
producer and handler throughput and per-batch latency at p50, p95 and p99.

Phase 2 (deployed, optional): publishes to the Terraform-deployed stream and
times how long the real Lambda, invoked by the event source mapping, takes to
land every event in S3.

Every phase must reconcile exactly: no missing, mismatched or misplaced rows.
Otherwise the script exits non-zero. The figures are measured against an
emulator on a CI runner. They are NOT AWS performance figures.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import uuid
from pathlib import Path

# Run as a script: make the shared contract in apps/api importable, as
# conftest.py does for pytest and the Terraform zip does for the Lambda.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

from aws_local import (  # noqa: E402
    clients,
    create_bucket,
    create_stream,
    percentile,
    read_stream,
    s3_put,
)
from lake_reader import list_keys, read_raw, reconcile  # noqa: E402
from landing import RAW_PREFIX, process_batch  # noqa: E402
from producer import put_price_events  # noqa: E402
from synthetic import make_events  # noqa: E402

BATCH = 100


def phase_in_process(aws, n_events: int) -> dict:
    suffix = uuid.uuid4().hex[:8]
    bucket, stream = f"bench-landing-{suffix}", f"bench-prices-{suffix}"
    create_bucket(aws["s3"], bucket)
    create_stream(aws["kinesis"], stream, shards=2)
    events = make_events(n_events, run_id=f"bench-{suffix}")

    t0 = time.perf_counter()
    stats = put_price_events(aws["kinesis"], stream, events)
    put_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    by_shard = read_stream(aws["kinesis"], stream, n_events, timeout=300)
    read_s = time.perf_counter() - t0

    put = s3_put(aws["s3"], bucket)
    latencies, objects = [], 0
    t0 = time.perf_counter()
    for records in by_shard.values():
        for i in range(0, len(records), BATCH):
            b0 = time.perf_counter()
            result = process_batch(records[i : i + BATCH], put)
            latencies.append((time.perf_counter() - b0) * 1000)
            objects += len(result.objects_written)
            if result.batch_item_failures:
                raise SystemExit(f"unexpected failures: {result.summary()}")
    land_s = time.perf_counter() - t0

    rec = reconcile(events, read_raw(aws["s3"], bucket))
    return {
        "events": n_events,
        "shards": len(by_shard),
        "records_per_shard": {k: len(v) for k, v in by_shard.items()},
        "put_records_calls": stats.calls,
        "put_retried_entries": stats.retried_entries,
        "producer_events_per_s": n_events / put_s,
        "get_records_events_per_s": n_events / read_s,
        "handler_events_per_s": n_events / land_s,
        "batches": len(latencies),
        "s3_objects_written": objects,
        "batch_latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": max(latencies),
        },
        "reconciliation": rec.as_dict(),
    }


def phase_deployed(aws, n_events: int, timeout: float) -> dict:
    bucket = os.environ["LANDING_BUCKET"]
    stream = os.environ["LANDING_STREAM"]
    run_id = f"bench-e2e-{uuid.uuid4().hex[:8]}"
    events = make_events(n_events, run_id=run_id)
    t0 = time.perf_counter()
    put_price_events(aws["kinesis"], stream, events)
    published_s = time.perf_counter() - t0
    first_seen = None
    rec = None
    polls = 0
    while time.perf_counter() - t0 < timeout:
        polls += 1
        landed = [
            (k, r)
            for k, r in read_raw(aws["s3"], bucket)
            if r["event_id"].startswith(run_id)
        ]
        if landed and first_seen is None:
            first_seen = time.perf_counter() - t0
        rec = reconcile(events, landed)
        if not rec.missing:
            break
        time.sleep(1)
    total_s = time.perf_counter() - t0
    return {
        "events": n_events,
        "publish_s": published_s,
        "first_object_visible_s": first_seen,
        "all_events_landed_s": total_s,
        "end_to_end_events_per_s": n_events / total_s,
        "poll_interval_s": 1,
        "polls": polls,
        "raw_objects_in_bucket": len(list_keys(aws["s3"], bucket, RAW_PREFIX + "/")),
        "reconciliation": rec.as_dict() if rec else None,
    }


def to_markdown(report: dict) -> str:
    lines = [
        "_Synthetic events · LocalStack "
        f"{report['localstack_version']} on `{report['host']}` · not AWS performance._",
        "",
    ]
    p1 = report["in_process"]
    lat = p1["batch_latency_ms"]
    r1 = p1["reconciliation"]
    lines += [
        f"**Phase 1: in-process handler** ({p1['events']:,} events, {p1['shards']} shards, "
        f"batches of {BATCH})",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Producer PutRecords | {p1['producer_events_per_s']:,.0f} events/s "
        f"({p1['put_records_calls']} calls, {p1['put_retried_entries']} retried) |",
        f"| GetRecords read-back | {p1['get_records_events_per_s']:,.0f} events/s |",
        f"| Handler → S3 landing | {p1['handler_events_per_s']:,.0f} events/s "
        f"({p1['s3_objects_written']} objects) |",
        f"| Batch latency p50 / p95 / p99 | {lat['p50']:.1f} / {lat['p95']:.1f} / "
        f"{lat['p99']:.1f} ms |",
        f"| Reconciled | {r1['unique_landed']:,}/{r1['expected']:,} unique, "
        f"{r1['missing']} missing, {r1['mismatched']} mismatched, "
        f"{r1['misplaced']} misplaced, {r1['duplicates']} duplicates |",
    ]
    p2 = report.get("deployed")
    if p2:
        r2 = p2["reconciliation"] or {}
        first = p2["first_object_visible_s"]
        lines += [
            "",
            f"**Phase 2: deployed Lambda via event source mapping** ({p2['events']:,} events)",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Publish time | {p2['publish_s']:.2f} s |",
            f"| First object visible | {first:.1f} s |"
            if first is not None
            else "| First object visible | never |",
            f"| All events landed | {p2['all_events_landed_s']:.1f} s (1 s polling) |",
            f"| End-to-end rate | {p2['end_to_end_events_per_s']:,.0f} events/s |",
            f"| Reconciled | {r2.get('unique_landed', 0):,}/{r2.get('expected', 0):,} "
            f"unique, {r2.get('missing')} missing, {r2.get('mismatched')} mismatched |",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=int, default=20_000)
    parser.add_argument("--e2e-events", type=int, default=0)
    parser.add_argument("--e2e-timeout", type=float, default=300)
    parser.add_argument("--report-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    aws = clients()
    report = {
        "data": "synthetic",
        "localstack_version": os.environ.get("LOCALSTACK_VERSION", "unknown"),
        "host": f"{platform.system()} {platform.machine()}, {os.cpu_count()} vCPU, "
        f"Python {platform.python_version()}",
        "in_process": phase_in_process(aws, args.events),
    }
    if args.e2e_events:
        report["deployed"] = phase_deployed(aws, args.e2e_events, args.e2e_timeout)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "landing-benchmark.json").write_text(
        json.dumps(report, indent=2)
    )
    md = to_markdown(report)
    (args.report_dir / "landing-benchmark.md").write_text(md)
    print(md)
    print(json.dumps(report, indent=2))

    ok = report["in_process"]["reconciliation"]["ok"]
    if "deployed" in report:
        ok = ok and bool(report["deployed"]["reconciliation"]["ok"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
