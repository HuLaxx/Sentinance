"""Open-loop and closed-loop HTTP load generation.

Open loop: request ``i`` is due at ``start + i / rate`` whatever happened to
earlier requests. Latency is measured from that due time, so when the server
stalls, the requests that *should* have been sent during the stall are charged
for the wait. This avoids the coordinated-omission error of closed-loop tools,
which stop sending while they wait and so never see the queue they caused.

Closed loop: ``concurrency`` workers send back to back. It finds peak
throughput, and its latency is service time only. Tests use it to show how
much a closed-loop tool understates tail latency during a stall.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from latency_bench.http1 import Http1Pool, HTTPError
from latency_bench.stats import summarize_ms

Clock = Callable[[], float]

# Dispatch lag above this means the load generator, not the server, was late.
GENERATOR_LAG_LIMIT_MS = 10.0


@dataclass(frozen=True)
class Sample:
    """Timings of one request, all from the same monotonic clock (seconds)."""

    intended: float  # when the schedule said the request was due
    started: float  # when the generator dispatched it
    sent: float  # when it got an in-flight slot and went to the client
    done: float  # when the full response body had arrived, or the error
    status: int | None
    error: str | None

    @property
    def latency(self) -> float:
        """Response time from the due time, including any queueing."""
        return self.done - self.intended

    @property
    def service_time(self) -> float:
        return self.done - self.sent

    @property
    def dispatch_lag(self) -> float:
        return self.started - self.intended


@dataclass
class RunResult:
    mode: str
    url: str
    target_rate: float | None
    concurrency: int
    window_s: float
    samples: list[Sample] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        samples = self.samples
        if not samples:
            return {"mode": self.mode, "requests": 0}
        first = min(s.intended for s in samples)
        last = max(s.done for s in samples)
        elapsed = max(last - first, 1e-9)
        errors = Counter(s.error for s in samples if s.error is not None)
        error_count = sum(errors.values())
        lag = summarize_ms(s.dispatch_lag for s in samples)
        return {
            "mode": self.mode,
            "url": self.url,
            "target_rps": self.target_rate,
            "concurrency": self.concurrency,
            "window_s": self.window_s,
            "requests": len(samples),
            "responses": sum(1 for s in samples if s.status is not None),
            "errors": error_count,
            "error_kinds": dict(sorted(errors.items())),
            "error_rate": round(error_count / len(samples), 6),
            "achieved_rps": round(len(samples) / elapsed, 2),
            "elapsed_s": round(elapsed, 3),
            # When the worst request was due, from the step's first due time:
            # lines a stall up with server or database activity.
            "worst_due_at_s": round(
                max(samples, key=lambda s: s.latency).intended - first, 3
            ),
            "latency_ms": summarize_ms(s.latency for s in samples),
            "service_ms": summarize_ms(s.service_time for s in samples),
            "dispatch_lag_ms": lag,
            "generator_limited": bool(
                self.mode == "open" and lag.get("p99", 0.0) > GENERATOR_LAG_LIMIT_MS
            ),
        }


# Must stay below the server's idle keep-alive timeout (uvicorn: 5 s). With
# equal timeouts the client sometimes reuses a connection at the moment the
# server closes it, and the request fails with ReadError: the first local run
# (with httpx's default 5 s) lost 2 requests that way.
CLIENT_KEEPALIVE_EXPIRY_S = 2.0


def make_client(
    base_url: str, max_connections: int, timeout_s: float = 10.0
) -> Http1Pool:
    """Keep-alive pool with one connection per in-flight request."""
    return Http1Pool(
        base_url,
        max_connections,
        timeout_s=timeout_s,
        keepalive_expiry_s=CLIENT_KEEPALIVE_EXPIRY_S,
    )


async def _send(
    client: Http1Pool, url: str, expected_status: int
) -> tuple[int | None, str | None]:
    try:
        status, _ = await client.get(url)
    except HTTPError as exc:
        return None, type(exc).__name__
    if status != expected_status:
        return status, f"status_{status}"
    return status, None


async def run_open_loop(
    client: Http1Pool,
    url: str,
    *,
    rate: float,
    duration_s: float,
    max_in_flight: int,
    expected_status: int = 200,
    clock: Clock = time.perf_counter,
) -> RunResult:
    """Send ``rate * duration_s`` requests on a fixed schedule."""
    if rate <= 0 or duration_s <= 0 or max_in_flight < 1:
        raise ValueError("rate, duration and max_in_flight must be positive")
    total = max(1, round(rate * duration_s))
    slots = asyncio.Semaphore(max_in_flight)

    async def one(due: float) -> Sample:
        started = clock()
        async with slots:
            sent = clock()
            status, error = await _send(client, url, expected_status)
            done = clock()
        return Sample(due, started, sent, done, status, error)

    start = clock() + 0.01
    tasks: list[asyncio.Task[Sample]] = []
    for i in range(total):
        due = start + i / rate
        # sleep(0) still yields, so dispatched requests start even when the
        # generator is catching up.
        await asyncio.sleep(max(0.0, due - clock()))
        tasks.append(asyncio.create_task(one(due)))
    samples = list(await asyncio.gather(*tasks))
    return RunResult("open", url, rate, max_in_flight, duration_s, samples)


async def run_closed_loop(
    client: Http1Pool,
    url: str,
    *,
    concurrency: int,
    duration_s: float,
    expected_status: int = 200,
    clock: Clock = time.perf_counter,
) -> RunResult:
    """``concurrency`` workers sending back to back for ``duration_s``."""
    if concurrency < 1 or duration_s <= 0:
        raise ValueError("concurrency and duration must be positive")
    deadline = clock() + duration_s

    async def worker() -> list[Sample]:
        out: list[Sample] = []
        while clock() < deadline:
            sent = clock()
            status, error = await _send(client, url, expected_status)
            out.append(Sample(sent, sent, sent, clock(), status, error))
        return out

    batches = await asyncio.gather(*(worker() for _ in range(concurrency)))
    samples = [sample for batch in batches for sample in batch]
    return RunResult("closed", url, None, concurrency, duration_s, samples)
