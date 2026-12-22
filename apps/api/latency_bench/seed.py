"""Seed a disposable database with SYNTHETIC data for the latency benchmark.

- Bulk-loads synthetic price events into ``raw_kafka_price_events`` with COPY,
  then runs ANALYZE so the planner sees realistic statistics.
- Runs ``EXPLAIN (ANALYZE, BUFFERS)`` on the exact query that
  ``/api/v1/market-events`` executes and fails if it scans the whole table
  instead of the ``(symbol, observed_at)`` index.
- Writes a pinned, content-addressed forecast report for
  ``/api/v1/forecast-evidence``.

Every row is labelled synthetic. Refuses to run unless
``LATENCY_BENCH_SEED_ENABLED=1``, so it is never pointed at a real ledger by
accident.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import asyncpg
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import make_url

TABLE = "raw_kafka_price_events"
INDEX = "ix_raw_kafka_price_symbol_time"
TOPIC = "sentinance.latency-bench.synthetic"
SOURCE = "synthetic"
COLUMNS = (
    "topic",
    "partition",
    "offset",
    "schema_version",
    "source",
    "source_event_id",
    "symbol",
    "observed_at",
    "price",
    "volume",
    "raw_event",
    "received_at",
)


def asyncpg_dsn(database_url: str) -> str:
    url = make_url(database_url)
    if not url.drivername.startswith("postgres"):
        raise ValueError("A PostgreSQL DATABASE_URL is required")
    return url.set(drivername="postgresql").render_as_string(hide_password=False)


def symbols(count: int) -> list[str]:
    base = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
    extra = [f"SYN{i:03d}USDT" for i in range(max(0, count - len(base)))]
    return (base + extra)[:count]


def synthetic_rows(
    total: int, symbol_names: list[str], now: datetime, seed: int
) -> Iterator[tuple[Any, ...]]:
    """Interleaved per-symbol random walks, one event per symbol per second."""
    rng = random.Random(seed)
    per_symbol = math.ceil(total / len(symbol_names))
    prices = {s: 100.0 + 50.0 * i for i, s in enumerate(symbol_names)}
    start = now - timedelta(seconds=per_symbol)
    emitted = 0
    for step in range(per_symbol):
        observed = start + timedelta(seconds=step)
        for partition, symbol in enumerate(symbol_names):
            if emitted >= total:
                return
            prices[symbol] *= math.exp(rng.gauss(0.0, 0.0005))
            price = Decimal(f"{prices[symbol]:.6f}")
            volume = Decimal(f"{rng.uniform(0.001, 5.0):.6f}")
            event_id = f"bench-{symbol}-{step}"
            raw_event = {
                "schema_version": 1,
                "source": SOURCE,
                "source_event_id": event_id,
                "symbol": symbol,
                "observed_at": observed.isoformat(),
                "price": str(price),
                "volume": str(volume),
                "provenance": {
                    "mode": "fixture",
                    "dataset": "synthetic-latency-benchmark",
                },
            }
            yield (
                TOPIC,
                partition,
                step,
                1,
                SOURCE,
                event_id,
                symbol,
                observed,
                price,
                volume,
                json.dumps(raw_event, separators=(",", ":")),
                now,
            )
            emitted += 1


def plan_nodes(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten an EXPLAIN (FORMAT JSON) plan tree into its nodes."""
    nodes: list[dict[str, Any]] = []
    stack = [plan]
    while stack:
        node = stack.pop()
        nodes.append(
            {
                "node": node.get("Node Type"),
                "relation": node.get("Relation Name"),
                "index": node.get("Index Name"),
                "actual_rows": node.get("Actual Rows"),
            }
        )
        stack.extend(reversed(node.get("Plans", [])))
    return nodes


def check_plan(explain: list[dict[str, Any]], table: str, index: str) -> dict[str, Any]:
    """Decide from EXPLAIN JSON whether the query reads the table by index."""
    root = explain[0]
    nodes = plan_nodes(root["Plan"])
    on_table = [n for n in nodes if n["relation"] == table]
    seq_scan = any(n["node"] == "Seq Scan" for n in on_table)
    uses_index = any(
        n["index"] == index and "Index" in str(n["node"]) for n in on_table
    )
    return {
        "uses_index": uses_index,
        "seq_scan": seq_scan,
        "ok": uses_index and not seq_scan,
        "nodes": nodes,
        "execution_ms": root.get("Execution Time"),
        "planning_ms": root.get("Planning Time"),
    }


def endpoint_sql(symbol: str, limit: int) -> str:
    from routers.market_event_router import latest_events_statement

    statement = latest_events_statement(symbol, limit)
    return str(
        statement.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )


async def seed_ledger(
    dsn: str, total: int, symbol_count: int, seed: int
) -> dict[str, Any]:
    names = symbols(symbol_count)
    now = datetime.now(UTC).replace(microsecond=0)
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute(f"DELETE FROM {TABLE} WHERE topic = $1", TOPIC)
        started = time.perf_counter()
        await conn.copy_records_to_table(
            TABLE,
            records=synthetic_rows(total, names, now, seed),
            columns=list(COLUMNS),
        )
        copy_s = time.perf_counter() - started
        # Settle the database before anything is measured. After a bulk load,
        # autovacuum's insert threshold schedules a VACUUM of the whole table
        # within a minute or so (seen locally 17 s after seeding), and the
        # load's dirty pages wait for a checkpoint. Doing both now keeps that
        # work out of the benchmark window.
        await conn.execute(f"VACUUM (ANALYZE) {TABLE}")
        checkpointed = True
        try:
            await conn.execute("CHECKPOINT")
        except asyncpg.InsufficientPrivilegeError:
            checkpointed = False
        rows = await conn.fetchval(f"SELECT count(*) FROM {TABLE}")
        sql = endpoint_sql("BTCUSDT", 20)
        raw = await conn.fetchval(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}")
        explain = json.loads(raw) if isinstance(raw, str) else raw
    finally:
        await conn.close()
    plan = check_plan(explain, TABLE, INDEX)
    return {
        "synthetic": True,
        "table": TABLE,
        "rows_in_table": rows,
        "rows_seeded": total,
        "symbols": names,
        "copy_seconds": round(copy_s, 3),
        "copy_rows_per_s": round(total / copy_s, 1) if copy_s > 0 else None,
        "vacuumed_and_analyzed": True,
        "checkpointed": checkpointed,
        "query": sql,
        "plan": plan,
    }


def write_forecast_report(directory: Path, points: int, seed: int) -> dict[str, Any]:
    from experiment_registry import register_report
    from forecast_model import evaluate_model

    rng = random.Random(seed)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    price = 100.0
    series = []
    for i in range(points):
        price *= math.exp(rng.gauss(0.0, 0.002))
        series.append((start + timedelta(minutes=i), price))
    train_end = int(points * 0.6)
    validation_end = int(points * 0.8)
    report = evaluate_model(series, train_end=train_end, validation_end=validation_end)
    report.update({"symbol": "BTCUSDT", "manifest_sha256": "0" * 64})
    digest = register_report(directory, report)
    path = directory / f"{digest}.json"
    return {
        "synthetic": True,
        "path": str(path),
        "sha256": digest,
        "bytes": path.stat().st_size,
        "test_rows": len(report.get("predictions", [])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", type=int, default=500_000)
    parser.add_argument("--symbols", type=int, default=10)
    parser.add_argument("--forecast-points", type=int, default=1_000)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args()

    if os.getenv("LATENCY_BENCH_SEED_ENABLED") != "1":
        raise SystemExit(
            "Refusing to seed: set LATENCY_BENCH_SEED_ENABLED=1 for a disposable database"
        )
    database_url = os.environ["DATABASE_URL"]
    ledger = asyncio.run(
        seed_ledger(asyncpg_dsn(database_url), args.events, args.symbols, args.seed)
    )
    forecast = write_forecast_report(args.report_dir, args.forecast_points, args.seed)
    manifest = {"ledger": ledger, "forecast_report": forecast}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    plan = ledger["plan"]
    print(
        f"Seeded {ledger['rows_seeded']:,} synthetic events "
        f"({ledger['copy_rows_per_s']:,} rows/s via COPY); "
        f"plan uses {INDEX}: {plan['uses_index']}, seq scan: {plan['seq_scan']}, "
        f"execution {plan['execution_ms']} ms"
    )
    print(f"Forecast report {forecast['sha256']} ({forecast['bytes']} bytes)")
    return 0 if plan["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
