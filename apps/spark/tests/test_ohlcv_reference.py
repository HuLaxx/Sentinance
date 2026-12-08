"""Unit tests for the dependency-free OHLCV reference model (no Spark)."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from helpers import T0, tick

from ohlcv_reference import deduplicate, reference_bars, watermark_after, window_start


def test_windows_are_epoch_aligned():
    at = datetime(2026, 11, 16, 10, 7, 42, 123000, tzinfo=UTC)
    assert window_start(at, timedelta(minutes=1)) == datetime(
        2026, 11, 16, 10, 7, tzinfo=UTC
    )
    assert window_start(at, timedelta(minutes=5)) == datetime(
        2026, 11, 16, 10, 5, tzinfo=UTC
    )


def test_naive_timestamps_are_rejected():
    with pytest.raises(ValueError):
        naive = datetime(2026, 11, 16, 10, 0, tzinfo=UTC).replace(tzinfo=None)
        window_start(naive, timedelta(minutes=1))


def test_ohlc_follows_event_time_not_arrival_order():
    arrivals = [
        tick("BTCUSDT", 50, "105"),
        tick("BTCUSDT", 5, "100"),  # earliest event, arrives second
        tick("BTCUSDT", 30, "110"),
        tick("BTCUSDT", 20, "95"),
    ]
    [bar] = reference_bars(arrivals)
    assert (bar.open, bar.high, bar.low, bar.close) == (
        Decimal(100),
        Decimal(110),
        Decimal(95),
        Decimal(105),
    )
    assert bar.tick_count == 4
    assert bar.first_event_at == T0 + timedelta(seconds=5)
    assert bar.last_event_at == T0 + timedelta(seconds=50)


def test_equal_timestamps_break_ties_by_source_then_event_id():
    a = tick("ETHUSDT", 10, "1", event_id="b")
    b = tick("ETHUSDT", 10, "2", event_id="a")
    [bar] = reference_bars([a, b])
    assert bar.open == Decimal(2) and bar.close == Decimal(1)


def test_duplicates_are_counted_once():
    t = tick("BTCUSDT", 1, "100", "3")
    unique = deduplicate([t, t, t])
    assert unique == [t]
    [bar] = reference_bars([t, t])
    assert bar.tick_count == 1 and bar.volume == Decimal(3)


def test_vwap_and_zero_volume():
    [bar] = reference_bars([tick("X1", 1, "10", "1"), tick("X1", 2, "20", "3")])
    assert bar.vwap == pytest.approx(17.5)
    [flat] = reference_bars([tick("X2", 1, "10", "0")])
    assert flat.vwap is None


def test_closed_before_keeps_only_finalised_windows():
    ticks = [tick("BTCUSDT", s, "1") for s in (0, 61, 125)]
    assert len(reference_bars(ticks)) == 3
    closed = reference_bars(ticks, closed_before=T0 + timedelta(minutes=2))
    assert [b.window_start for b in closed] == [T0, T0 + timedelta(minutes=1)]


def test_watermark_is_max_event_time_minus_delay():
    ticks = [tick("BTCUSDT", s, "1") for s in (30, 400, 90)]
    assert watermark_after(ticks, timedelta(minutes=2)) == T0 + timedelta(seconds=280)
    assert watermark_after([], timedelta(minutes=2)) is None
