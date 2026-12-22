"""GC pause, event-loop lag and DB connection metrics, and the heap freeze."""

import asyncio
import gc
import time

from prometheus_client import REGISTRY, generate_latest
from sqlalchemy import create_engine, text

from latency_bench.stats import counter_value, parse_histograms
from runtime_metrics import (
    GC_BUCKETS,
    GCPauseRecorder,
    count_new_db_connections,
    freeze_startup_heap,
    install_gc_pause_metrics,
    monitor_event_loop_lag,
)


def test_recorder_buckets_pauses_by_generation():
    recorder = GCPauseRecorder()
    for generation, pause in ((0, 0.0002), (2, 0.03), (2, 2.0)):
        recorder.callback("start", {"generation": generation})
        recorder._started -= pause  # pretend the collection took `pause`
        recorder.callback("stop", {"generation": generation})
    recorder.callback("stop", {"generation": 7})  # ignored
    family = next(recorder.collect())
    gen2 = [s for s in family.samples if s.labels.get("generation") == "2"]
    buckets = {s.labels["le"]: s.value for s in gen2 if s.name.endswith("_bucket")}
    assert buckets["0.025"] == 0 and buckets["0.05"] == 1
    assert buckets["1.0"] == 1 and buckets["+Inf"] == 2
    count = next(s.value for s in gen2 if s.name.endswith("_count"))
    assert count == 2
    assert len(recorder.counts[0]) == len(GC_BUCKETS) + 1


def test_installed_recorder_sees_real_collections_once():
    recorder = install_gc_pause_metrics()
    assert recorder is install_gc_pause_metrics()  # idempotent
    before = sum(recorder.counts[2])
    gc.collect(2)
    gc.collect(2)
    assert sum(recorder.counts[2]) == before + 2
    series = parse_histograms(
        generate_latest(REGISTRY).decode(), "sentinance_gc_pause_seconds"
    )
    assert series[(("generation", "2"),)].count >= 2
    assert gc.callbacks.count(recorder.callback) == 1


async def test_event_loop_lag_captures_a_blocking_call():
    def lag_sum() -> float:
        return REGISTRY.get_sample_value("sentinance_event_loop_lag_seconds_sum") or 0.0

    before = lag_sum()
    task = asyncio.create_task(monitor_event_loop_lag(0.01))
    await asyncio.sleep(0.05)
    time.sleep(0.15)  # noqa: ASYNC251 - blocking the loop is the point
    await asyncio.sleep(0.05)
    task.cancel()
    assert lag_sum() - before >= 0.1


def test_new_database_connections_are_counted_once_per_engine():
    def opened() -> float:
        return (
            counter_value(
                generate_latest(REGISTRY).decode(),
                "sentinance_db_connections_opened_total",
            )
            or 0.0
        )

    engine = create_engine("sqlite://")
    count_new_db_connections(engine)
    count_new_db_connections(engine)  # no double counting
    before = opened()
    with engine.connect() as conn:
        conn.execute(text("select 1"))
    assert opened() - before == 1
    engine.dispose()


def test_freeze_moves_the_heap_out_of_full_collections():
    try:
        frozen = freeze_startup_heap()
        assert frozen == gc.get_freeze_count() > 1000
    finally:
        gc.unfreeze()
    assert gc.get_freeze_count() == 0
