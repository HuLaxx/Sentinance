"""Pure-Python reference model for the streaming OHLCV job.

The Spark Structured Streaming job in ``price_stream_ohlcv.py`` must produce
exactly the bars this module computes from the same accepted ticks. Keeping an
independent, dependency-free implementation lets the tests compare Spark's
output against a value computed without Spark, rather than against itself.

Semantics mirrored from the streaming job:

* Tumbling event-time windows aligned to the Unix epoch (Spark's default).
* Duplicates are identified by ``(source, symbol, event_id, observed_at)``;
  the first occurrence wins.
* ``open``/``close`` are the prices of the earliest/latest tick ordered by
  ``(observed_at, source, event_id)`` so ties are deterministic.
* ``vwap`` is ``sum(price * volume) / sum(volume)`` in floating point and is
  ``None`` when the bar has zero volume.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class Tick:
    source: str
    event_id: str
    symbol: str
    observed_at: datetime
    price: Decimal
    volume: Decimal

    @property
    def dedup_key(self) -> tuple[str, str, str, datetime]:
        return (self.source, self.symbol, self.event_id, self.observed_at)

    @property
    def order_key(self) -> tuple[datetime, str, str]:
        return (self.observed_at, self.source, self.event_id)


@dataclass(frozen=True)
class Bar:
    symbol: str
    window_start: datetime
    window_end: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    tick_count: int
    vwap: float | None
    first_event_at: datetime
    last_event_at: datetime


def window_start(observed_at: datetime, window: timedelta) -> datetime:
    """Floor ``observed_at`` to an epoch-aligned tumbling window."""
    if observed_at.tzinfo is None:
        raise ValueError("observed_at must be timezone aware")
    elapsed = observed_at.astimezone(UTC) - EPOCH
    whole = elapsed // window
    return EPOCH + whole * window


def deduplicate(ticks: Iterable[Tick]) -> list[Tick]:
    seen: set[tuple[str, str, str, datetime]] = set()
    unique: list[Tick] = []
    for tick in ticks:
        if tick.dedup_key in seen:
            continue
        seen.add(tick.dedup_key)
        unique.append(tick)
    return unique


def reference_bars(
    ticks: Iterable[Tick],
    *,
    window: timedelta = timedelta(minutes=1),
    closed_before: datetime | None = None,
) -> list[Bar]:
    """Compute OHLCV bars for ``ticks``.

    ``closed_before`` keeps only windows whose end is at or before that
    instant, which is how an append-mode streaming aggregation finalises
    windows once the watermark has passed them.
    """
    groups: dict[tuple[str, datetime], list[Tick]] = {}
    for tick in deduplicate(ticks):
        start = window_start(tick.observed_at, window)
        groups.setdefault((tick.symbol, start), []).append(tick)

    bars: list[Bar] = []
    for (symbol, start), members in groups.items():
        end = start + window
        if closed_before is not None and end > closed_before:
            continue
        ordered = sorted(members, key=lambda t: t.order_key)
        prices = [t.price for t in ordered]
        total_volume = sum((t.volume for t in ordered), Decimal(0))
        notional = sum(float(t.price) * float(t.volume) for t in ordered)
        volume_f = sum(float(t.volume) for t in ordered)
        bars.append(
            Bar(
                symbol=symbol,
                window_start=start,
                window_end=end,
                open=ordered[0].price,
                high=max(prices),
                low=min(prices),
                close=ordered[-1].price,
                volume=total_volume,
                tick_count=len(ordered),
                vwap=(notional / volume_f) if volume_f > 0 else None,
                first_event_at=ordered[0].observed_at,
                last_event_at=ordered[-1].observed_at,
            )
        )
    return sorted(bars, key=lambda b: (b.symbol, b.window_start))


def watermark_after(ticks: Iterable[Tick], delay: timedelta) -> datetime | None:
    """Spark's watermark once ``ticks`` have been processed: max event time - delay."""
    latest = max((t.observed_at for t in ticks), default=None)
    return None if latest is None else latest - delay
