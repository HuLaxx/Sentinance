"""Runtime metrics that explain latency stalls, and a GC tuning step.

- ``sentinance_gc_pause_seconds{generation}``: every garbage-collector pause.
- ``sentinance_event_loop_lag_seconds``: how late a 20 ms timer fires, which
  captures anything that blocks the event loop (GC, CPU-bound code).
- ``sentinance_db_connections_opened_total``: new PostgreSQL connections, so
  pool churn under bursts is visible.

``freeze_startup_heap()`` moves the ~160,000 objects created while importing
the app into CPython's permanent generation. Full collections then skip them:
locally a gen-2 pause fell from 85-140 ms to ~2.5 ms. Disable it with
``SENTINANCE_GC_FREEZE=0``.

Imports only the standard library eagerly: ``database.py`` imports this
module, and several isolated CI jobs install a minimal dependency set.

The GC callback never touches a lock: it only bumps preallocated integer
counters, and a custom collector turns them into a histogram at scrape time.
A callback that called ``Histogram.observe`` could deadlock if a collection
started while the same thread held that metric's lock.
"""

from __future__ import annotations

import asyncio
import bisect
import gc
import time
from collections.abc import Iterator
from typing import Any

GC_BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
LOOP_LAG_INTERVAL_S = 0.02


class GCPauseRecorder:
    """Lock-free per-generation pause histogram fed by ``gc.callbacks``."""

    def __init__(self, buckets: tuple[float, ...] = GC_BUCKETS) -> None:
        self.buckets = buckets
        # counts[generation][i] for bucket i; the last slot is +Inf.
        self.counts = [[0] * (len(buckets) + 1) for _ in range(3)]
        self.sums = [0.0, 0.0, 0.0]
        self._started = 0.0

    def callback(self, phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            self._started = time.perf_counter()
            return
        elapsed = time.perf_counter() - self._started
        generation = info.get("generation", 0)
        if not 0 <= generation <= 2:
            return
        self.counts[generation][bisect.bisect_left(self.buckets, elapsed)] += 1
        self.sums[generation] += elapsed

    def collect(self) -> Iterator[Any]:
        from prometheus_client.core import HistogramMetricFamily

        family = HistogramMetricFamily(
            "sentinance_gc_pause_seconds",
            "Garbage-collector pause duration by generation",
            labels=["generation"],
        )
        for generation in range(3):
            cumulative = 0
            buckets = []
            for bound, count in zip(
                [*self.buckets, float("inf")], self.counts[generation], strict=True
            ):
                cumulative += count
                buckets.append(
                    ("+Inf" if bound == float("inf") else str(bound), cumulative)
                )
            family.add_metric([str(generation)], buckets, self.sums[generation])
        yield family


_GC_RECORDER: GCPauseRecorder | None = None


def install_gc_pause_metrics() -> GCPauseRecorder | None:
    """Register the GC pause histogram once per process."""
    global _GC_RECORDER
    if _GC_RECORDER is not None:
        return _GC_RECORDER
    try:
        from prometheus_client import REGISTRY
    except ImportError:
        return None
    recorder = GCPauseRecorder()
    REGISTRY.register(recorder)  # type: ignore[arg-type]
    gc.callbacks.append(recorder.callback)
    _GC_RECORDER = recorder
    return recorder


def freeze_startup_heap() -> int:
    """Collect once, then exclude every surviving object from future GC scans."""
    gc.collect()
    gc.freeze()
    frozen = gc.get_freeze_count()
    try:
        import structlog

        structlog.get_logger().info("gc_startup_heap_frozen", objects=frozen)
    except ImportError:  # pragma: no cover - isolated workflows may omit it
        pass
    return frozen


try:
    from prometheus_client import Counter, Histogram

    LOOP_LAG = Histogram(
        "sentinance_event_loop_lag_seconds",
        "How late a 20 ms asyncio timer fired",
        buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
    )
    DB_CONNECTIONS_OPENED = Counter(
        "sentinance_db_connections_opened_total",
        "New PostgreSQL connections opened by the pool",
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:  # pragma: no cover - prometheus is a hard dependency in CI
    PROMETHEUS_AVAILABLE = False


async def monitor_event_loop_lag(interval_s: float = LOOP_LAG_INTERVAL_S) -> None:
    """Run forever, recording how late each timer wake-up is."""
    if not PROMETHEUS_AVAILABLE:
        return
    while True:
        started = time.perf_counter()
        await asyncio.sleep(interval_s)
        LOOP_LAG.observe(max(0.0, time.perf_counter() - started - interval_s))


def count_new_db_connections(engine: Any) -> None:
    """Count connections the SQLAlchemy pool opens for this engine."""
    if not PROMETHEUS_AVAILABLE:
        return
    from sqlalchemy import event

    target = getattr(engine, "sync_engine", engine)
    if not event.contains(target, "connect", _on_db_connect):
        event.listen(target, "connect", _on_db_connect)


def _on_db_connect(dbapi_connection: Any, connection_record: Any) -> None:
    DB_CONNECTIONS_OPENED.inc()
