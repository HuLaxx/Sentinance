"""Runs in the toolbox pod: steady load through the api Service.

usage: python - SECONDS WORKERS

Every request opens a new connection, so kube-proxy picks a pod each time and a
pod that stops serving too early shows up as a failure.
"""

import asyncio
import json
import sys
import time
from collections import Counter

import httpx

URL = "http://api:8000/api/v1/market-events?symbol=BTCUSDT&limit=5"


NO_KEEPALIVE = httpx.Limits(max_keepalive_connections=0)


async def main(seconds: float, workers: int) -> None:
    latencies: list[float] = []
    failures: Counter[str] = Counter()
    deadline = time.monotonic() + seconds

    async def worker(client: httpx.AsyncClient) -> None:
        while time.monotonic() < deadline:
            started = time.perf_counter()
            try:
                response = await client.get(URL)
                if response.status_code == 200:
                    latencies.append((time.perf_counter() - started) * 1000)
                else:
                    failures[f"HTTP {response.status_code}"] += 1
            except httpx.HTTPError as exc:
                failures[type(exc).__name__] += 1
            await asyncio.sleep(0.05)

    started = time.monotonic()
    async with httpx.AsyncClient(timeout=10, limits=NO_KEEPALIVE) as client:
        await asyncio.gather(*(worker(client) for _ in range(workers)))
    elapsed = time.monotonic() - started
    latencies.sort()

    def pct(q: float) -> float | None:
        if not latencies:
            return None
        return round(latencies[min(len(latencies) - 1, int(q * len(latencies)))], 1)

    total = len(latencies) + sum(failures.values())
    print(
        json.dumps(
            {
                "requests": total,
                "failed": sum(failures.values()),
                "failures": dict(failures),
                "rps": round(total / elapsed, 1),
                "p50_ms": pct(0.50),
                "p95_ms": pct(0.95),
                "p99_ms": pct(0.99),
                "seconds": round(elapsed, 1),
            }
        )
    )


asyncio.run(main(float(sys.argv[1]), int(sys.argv[2])))
