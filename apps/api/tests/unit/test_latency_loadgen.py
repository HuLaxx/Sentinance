"""The load generator against a real uvicorn server on a loopback socket.

The key property: during a server stall, an open-loop generator charges the
wait to every request that was due, while a closed-loop generator sends only
one request and so hides the stall from its percentiles (coordinated
omission).
"""

import asyncio
import itertools
import socket
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from latency_bench.loadgen import (
    CLIENT_KEEPALIVE_EXPIRY_S,
    make_client,
    run_closed_loop,
    run_open_loop,
)

STALL = {"start": 0.0, "end": 0.0}


def stub_app() -> FastAPI:
    app = FastAPI()

    @app.get("/fast")
    async def fast() -> dict:
        return {"ok": True}

    @app.get("/slow")
    async def slow() -> dict:
        await asyncio.sleep(0.02)
        return {"ok": True}

    @app.get("/stall")
    async def stall() -> dict:
        now = time.monotonic()
        if STALL["start"] <= now < STALL["end"]:
            await asyncio.sleep(STALL["end"] - now)
        return {"ok": True}

    @app.get("/fail")
    async def fail() -> JSONResponse:
        return JSONResponse({"error": "boom"}, status_code=500)

    return app


@pytest.fixture(scope="module")
def base_url():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(stub_app(), log_level="error", lifespan="off", access_log=False)
    )
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, daemon=True
    )
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("stub server did not start")
        time.sleep(0.01)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)
    sock.close()


def arm_stall(after_s: float, length_s: float) -> None:
    now = time.monotonic()
    STALL["start"] = now + after_s
    STALL["end"] = now + after_s + length_s


async def test_open_loop_sends_on_schedule(base_url):
    async with make_client(base_url, 32) as client:
        result = await run_open_loop(
            client, base_url + "/fast", rate=200, duration_s=1.0, max_in_flight=32
        )
    summary = result.summary()
    assert summary["requests"] == 200
    assert summary["errors"] == 0
    assert summary["responses"] == 200
    due = sorted(s.intended for s in result.samples)
    gaps = [b - a for a, b in itertools.pairwise(due)]
    assert min(gaps) == pytest.approx(0.005, abs=1e-9)
    assert max(gaps) == pytest.approx(0.005, abs=1e-9)
    assert 170 <= summary["achieved_rps"] <= 220
    assert all(s.done >= s.sent >= s.started for s in result.samples)


async def test_open_loop_counts_the_stall_that_closed_loop_hides(base_url):
    async with make_client(base_url, 64) as client:
        arm_stall(after_s=0.5, length_s=0.5)
        open_result = await run_open_loop(
            client, base_url + "/stall", rate=200, duration_s=2.0, max_in_flight=64
        )
        arm_stall(after_s=0.5, length_s=0.5)
        closed_result = await run_closed_loop(
            client, base_url + "/stall", concurrency=1, duration_s=2.0
        )
    open_summary = open_result.summary()
    closed_summary = closed_result.summary()
    assert open_summary["errors"] == closed_summary["errors"] == 0

    # About a quarter of the open-loop requests were due during the stall.
    stalled = sum(1 for s in open_result.samples if s.latency > 0.1)
    assert 0.15 * len(open_result.samples) <= stalled <= 0.35 * len(open_result.samples)
    assert open_summary["latency_ms"]["p95"] > 200

    # The closed loop saw the stall exactly once, so its p95 looks healthy.
    assert closed_summary["latency_ms"]["max"] > 300
    assert closed_summary["latency_ms"]["p95"] < 50
    assert open_summary["latency_ms"]["p95"] > 10 * closed_summary["latency_ms"]["p95"]


async def test_saturation_shows_as_queueing_not_service_time(base_url):
    # One in-flight slot and a 20 ms handler: capacity is under 50 rps.
    async with make_client(base_url, 1) as client:
        result = await run_open_loop(
            client, base_url + "/slow", rate=100, duration_s=0.6, max_in_flight=1
        )
    summary = result.summary()
    assert summary["errors"] == 0
    assert summary["achieved_rps"] < 60
    assert summary["service_ms"]["p99"] < 150
    # The last requests waited behind the whole backlog.
    assert summary["latency_ms"]["p99"] > 400
    assert summary["latency_ms"]["max"] > summary["service_ms"]["max"]


async def test_error_statuses_and_connection_failures_are_counted(base_url):
    async with make_client(base_url, 4) as client:
        failing = await run_open_loop(
            client, base_url + "/fail", rate=50, duration_s=0.2, max_in_flight=4
        )
    summary = failing.summary()
    assert summary["errors"] == summary["requests"] == 10
    assert summary["error_kinds"] == {"status_500": 10}
    assert summary["error_rate"] == 1.0
    assert summary["responses"] == 10

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    dead_port = probe.getsockname()[1]
    probe.close()
    dead_url = f"http://127.0.0.1:{dead_port}"
    async with make_client(dead_url, 2, timeout_s=2.0) as client:
        refused = await run_closed_loop(
            client, dead_url + "/x", concurrency=1, duration_s=0.1
        )
    refused_summary = refused.summary()
    assert refused_summary["responses"] == 0
    assert set(refused_summary["error_kinds"]) == {"ConnectError"}


def test_client_keepalive_expires_before_uvicorn_closes_idle_connections():
    assert CLIENT_KEEPALIVE_EXPIRY_S < uvicorn.Config(app=None).timeout_keep_alive


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate": 0, "duration_s": 1, "max_in_flight": 1},
        {"rate": 1, "duration_s": 0, "max_in_flight": 1},
        {"rate": 1, "duration_s": 1, "max_in_flight": 0},
    ],
)
async def test_open_loop_rejects_invalid_parameters(kwargs):
    async with make_client("http://127.0.0.1:1", 1) as client:
        with pytest.raises(ValueError):
            await run_open_loop(client, "http://127.0.0.1:1/", **kwargs)
