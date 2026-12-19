"""Synthetic tick generation and Spark-row comparison helpers.

All ticks here are SYNTHETIC test fixtures, not observed exchange quotes.
"""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from price_event_contract import make_price_v1

from ohlcv_reference import Bar, Tick

T0 = datetime(2026, 11, 16, 10, 0, 0, tzinfo=UTC)
SOURCE = "fixture_exchange"


def tick(
    symbol: str,
    seconds: float,
    price: str,
    volume: str = "1",
    *,
    event_id: str | None = None,
    source: str = SOURCE,
) -> Tick:
    observed = T0 + timedelta(seconds=seconds)
    return Tick(
        source=source,
        event_id=event_id or f"{symbol}-{int(seconds * 1000)}",
        symbol=symbol,
        observed_at=observed,
        price=Decimal(price),
        volume=Decimal(volume),
    )


def envelope(t: Tick) -> dict:
    return make_price_v1(
        source=t.source,
        event_id=t.event_id,
        symbol=t.symbol,
        observed_at=t.observed_at,
        price=t.price,
        volume=t.volume,
    )


def grid_ticks(
    symbols: list[str], minutes: range, step_seconds: int = 10
) -> list[Tick]:
    """Deterministic synthetic ticks: a smooth price path per symbol."""
    ticks: list[Tick] = []
    for s_idx, symbol in enumerate(symbols):
        base = 100 + 50 * s_idx
        for minute in minutes:
            for sec in range(0, 60, step_seconds):
                n = minute * 60 + sec
                price = Decimal(str(round(base + 3 * math.sin(n / 37) + n / 100, 4)))
                volume = Decimal(str(1 + (n % 7) / 4))
                ticks.append(tick(symbol, n, str(price), str(volume)))
    return ticks


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def bar_key(row_or_bar) -> tuple:
    """Comparable tuple for a Spark Row or a reference Bar."""
    if isinstance(row_or_bar, Bar):
        b = row_or_bar
        return (
            b.symbol,
            _utc(b.window_start),
            _utc(b.window_end),
            Decimal(b.open),
            Decimal(b.high),
            Decimal(b.low),
            Decimal(b.close),
            Decimal(b.volume),
            int(b.tick_count),
            _utc(b.first_event_at),
            _utc(b.last_event_at),
        )
    get = row_or_bar.__getitem__
    return (
        get("symbol"),
        _utc(get("window_start")),
        _utc(get("window_end")),
        Decimal(get("open")),
        Decimal(get("high")),
        Decimal(get("low")),
        Decimal(get("close")),
        Decimal(get("volume")),
        int(get("tick_count")),
        _utc(get("first_event_at")),
        _utc(get("last_event_at")),
    )


def assert_bars_equal(rows, expected: list[Bar]) -> None:
    got = sorted((bar_key(r) for r in rows), key=lambda k: (k[0], k[1]))
    want = sorted((bar_key(b) for b in expected), key=lambda k: (k[0], k[1]))
    window_keys = [(k[0], k[1]) for k in got]
    assert len(window_keys) == len(set(window_keys)), "duplicate bars emitted"
    assert got == want
    vwap_got = {(r["symbol"], _utc(r["window_start"])): r["vwap"] for r in rows}
    for b in expected:
        v = vwap_got[(b.symbol, _utc(b.window_start))]
        if b.vwap is None:
            assert v is None
        else:
            assert math.isclose(v, b.vwap, rel_tol=1e-9)


def wait_for(predicate, timeout: float = 120.0, interval: float = 1.0, what: str = ""):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    raise TimeoutError(f"timed out waiting for {what}; last={last!r}")
