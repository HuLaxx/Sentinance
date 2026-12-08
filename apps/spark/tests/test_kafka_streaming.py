"""Spark Structured Streaming against a real Kafka broker.

Every tick is a SYNTHETIC fixture. The scenarios publish in phases so that
micro-batch boundaries, and therefore the watermark each batch sees, are
deterministic.
"""

from __future__ import annotations

import random
from datetime import timedelta

import pytest
from helpers import T0, assert_bars_equal, envelope, grid_ticks, tick, wait_for

from ohlcv_reference import reference_bars

pytestmark = [pytest.mark.spark, pytest.mark.kafka]

WATERMARK = timedelta(minutes=2)


def _cfg(kafka, topic, tmp_path, name):
    from price_stream_ohlcv import StreamConfig

    return StreamConfig(
        bootstrap_servers=kafka.bootstrap,
        topic=topic,
        output_path=str(tmp_path / "bars"),
        quarantine_path=str(tmp_path / "quarantine"),
        checkpoint_path=str(tmp_path / "checkpoint"),
        window="1 minute",
        watermark="2 minutes",
        processing_time="500 milliseconds",
        query_name=name,
    )


def _read(spark, path):
    try:
        return spark.read.parquet(path).collect()
    except Exception as exc:  # nothing committed by the sink yet
        if any(
            m in str(exc)
            for m in ("PATH_NOT_FOUND", "Path does not exist", "infer schema")
        ):
            return []
        raise


def _windows(rows):
    return {(r["symbol"], r["window_start"].replace(tzinfo=None)) for r in rows}


def _expect_windows(bars):
    return {(b.symbol, b.window_start.replace(tzinfo=None)) for b in bars}


def _rows_covering(spark, path, bars):
    """Rows once every expected window is present, else None (for wait_for)."""
    rows = _read(spark, path)
    return rows if _windows(rows) >= _expect_windows(bars) else None


def _at_least(spark, path, n):
    rows = _read(spark, path)
    return rows if len(rows) >= n else None


def _stop(*queries):
    for q in queries:
        q.stop()
    for q in queries:
        assert q.exception() is None, q.exception()


def test_watermark_late_data_dedup_and_quarantine(spark, kafka, tmp_path):
    from price_stream_ohlcv import late_rows_dropped, start_pipeline

    topic = kafka.create_topic(partitions=3)
    cfg = _cfg(kafka, topic, tmp_path, "ohlcv_late_data")
    bars_q, quarantine_q = start_pipeline(spark, cfg)
    try:
        # Phase A: 3 minutes of ticks for two symbols, shuffled arrival order,
        # republished duplicates, poison records, then a tick at 10:06 that
        # moves the watermark to 10:04.
        phase_a = grid_ticks(["BTCUSDT", "ETHUSDT"], range(3))
        advance = tick("BTCUSDT", 6 * 60, "130", "1", event_id="advance-1")
        duplicates = random.Random(3).sample(phase_a, 8)
        arrivals = phase_a + duplicates + [advance]
        random.Random(5).shuffle(arrivals)
        poison = [
            "not json",
            {**envelope(phase_a[0]), "schema_version": 2},
            {**envelope(phase_a[1]), "timestamp": "2026-11-16T10:00:00"},
            {**envelope(phase_a[2]), "data": {"price": "-5", "volume": "1"}},
        ]
        kafka.publish(topic, [envelope(t) for t in arrivals] + poison)
        bars_q.processAllAvailable()
        quarantine_q.processAllAvailable()

        # Windows ending at or before the 10:04 watermark are finalised by the
        # following no-data micro-batch.
        first_closed = reference_bars(phase_a, closed_before=T0 + timedelta(minutes=4))
        wait_for(
            lambda: _rows_covering(spark, cfg.output_path, first_closed),
            what="windows finalised by the 10:04 watermark",
        )

        # Phase B: one tick far behind the watermark (must be dropped) and one
        # out-of-order tick still inside the allowed lateness (must count).
        late = tick("BTCUSDT", 65, "999999", "50", event_id="late-1")
        on_time = tick("BTCUSDT", 4 * 60 + 30, "120", "2")
        kafka.publish(topic, [envelope(late), envelope(on_time)])
        bars_q.processAllAvailable()

        # Phase C: flush ticks at 10:30 move the watermark to 10:28.
        flush = [tick(s, 30 * 60, "1") for s in ("BTCUSDT", "ETHUSDT")]
        kafka.publish(topic, [envelope(t) for t in flush])
        bars_q.processAllAvailable()

        accepted = phase_a + [advance, on_time]
        expected = reference_bars(accepted, closed_before=T0 + timedelta(minutes=28))
        rows = wait_for(
            lambda: _rows_covering(spark, cfg.output_path, expected),
            what="all windows before 10:28",
        )
        assert_bars_equal(rows, expected)
        assert all(r["high"] < 999999 for r in rows), "late tick leaked into a bar"
        assert late_rows_dropped(bars_q) >= 1

        quarantine_q.processAllAvailable()
        rejects = wait_for(
            lambda: _at_least(spark, cfg.quarantine_path, len(poison)),
            what="quarantined poison records",
        )
        assert sorted(r["reject_reason"] for r in rejects) == sorted(
            [
                "not_a_price_update_object",
                "unsupported_schema_version",
                "invalid_or_naive_timestamp",
                "non_canonical_price",
            ]
        )
        assert all(r["topic"] == topic and r["offset"] is not None for r in rejects)
    finally:
        _stop(bars_q, quarantine_q)


def test_restart_resumes_from_checkpoint_without_duplicates(spark, kafka, tmp_path):
    from price_stream_ohlcv import start_pipeline

    topic = kafka.create_topic(partitions=3)
    cfg = _cfg(kafka, topic, tmp_path, "ohlcv_restart")

    phase_a = grid_ticks(["BTCUSDT", "SOLUSDT"], range(3), step_seconds=15)
    advance = tick("SOLUSDT", 6 * 60, "40", "1", event_id="advance-1")
    kafka.publish(topic, [envelope(t) for t in phase_a + [advance]])

    first, first_q = start_pipeline(spark, cfg)
    try:
        first.processAllAvailable()
        closed = reference_bars(phase_a, closed_before=T0 + timedelta(minutes=4))
        wait_for(
            lambda: _rows_covering(spark, cfg.output_path, closed),
            what="pre-restart windows",
        )
    finally:
        _stop(first, first_q)
    rows_before_restart = len(_read(spark, cfg.output_path))

    # While the job is down: new ticks, a republished copy of the 10:06 tick
    # (still inside the watermark, so de-duplicated from restored state) and a
    # republished copy of an old tick (behind the watermark, so dropped).
    # Starts at 10:05, strictly after the restored 10:04 watermark.
    phase_b = grid_ticks(["BTCUSDT", "SOLUSDT"], range(5, 7), step_seconds=15)
    republished = [advance, phase_a[0]]
    flush = [tick(s, 30 * 60, "1") for s in ("BTCUSDT", "SOLUSDT")]
    resumed_messages = phase_b + republished + flush
    kafka.publish(topic, [envelope(t) for t in resumed_messages])

    second, second_q = start_pipeline(spark, cfg)
    try:
        second.processAllAvailable()
        expected = reference_bars(
            phase_a + [advance] + phase_b, closed_before=T0 + timedelta(minutes=28)
        )
        rows = wait_for(
            lambda: _rows_covering(spark, cfg.output_path, expected),
            what="post-restart windows",
        )
        assert_bars_equal(rows, expected)
        assert len(rows) > rows_before_restart
        # The resumed query read only records published after the restart:
        # Kafka offsets came from the checkpoint, nothing was re-consumed.
        consumed = sum(p["numInputRows"] for p in second.recentProgress)
        assert consumed == len(resumed_messages)
    finally:
        _stop(second, second_q)
