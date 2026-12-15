"""A Redis outage must be survivable without restarting the API process.

Found while deploying to Kubernetes, where Redis can start after the API or be
rescheduled under it. Synthetic clients only; the kind smoke test covers the
same behaviour against a real Redis pod.
"""

import asyncio
import re
import socket
from unittest.mock import AsyncMock, Mock

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

import core.redis as core_redis
from managers import connection_manager
from services import price_stream


@pytest.fixture(autouse=True)
def _isolated_redis_client(monkeypatch):
    monkeypatch.setattr(core_redis, "_redis_client", None)


@pytest.mark.asyncio
async def test_client_is_usable_once_redis_appears_after_a_failed_start(monkeypatch):
    client = Mock()
    client.ping = AsyncMock(side_effect=[RedisConnectionError("not up yet"), True])
    monkeypatch.setattr(core_redis.redis, "from_url", lambda *_a, **_k: client)

    with pytest.raises(RedisConnectionError):
        await core_redis.init_redis()

    assert await core_redis.get_redis().ping() is True


@pytest.mark.asyncio
async def test_sockets_detect_a_peer_that_vanished_without_closing(monkeypatch):
    """Inspects a real socket: the options must reach the kernel."""

    async def fake_redis(reader, writer):
        # One reply per command: the client pipelines its handshake.
        while data := await reader.read(1024):
            writer.write(b"+OK\r\n" * len(re.findall(rb"\*\d+\r\n", data)))

    server = await asyncio.start_server(fake_redis, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setenv("REDIS_URL", f"redis://127.0.0.1:{port}/0")
    await asyncio.wait_for(core_redis.init_redis(), timeout=5)
    pool = core_redis.get_redis().connection_pool
    connection = await pool.get_connection("PING")
    try:
        sock = connection._writer.transport.get_extra_info("socket")
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
        idle, every, count = (
            sock.getsockopt(socket.IPPROTO_TCP, option)
            for option in (
                socket.TCP_KEEPIDLE,
                socket.TCP_KEEPINTVL,
                socket.TCP_KEEPCNT,
            )
        )
        assert idle + every * count <= 30
    finally:
        await pool.release(connection)
        await core_redis.close_redis()
        server.close()


@pytest.mark.asyncio
async def test_connection_log_never_contains_the_redis_password(monkeypatch):
    client = Mock()
    client.ping = AsyncMock(return_value=True)
    log = Mock()
    monkeypatch.setattr(core_redis.redis, "from_url", lambda *_a, **_k: client)
    monkeypatch.setattr(core_redis, "log", log)
    monkeypatch.setenv("REDIS_URL", "redis://:hunter2-synthetic@redis:6379/0")

    await core_redis.init_redis()

    assert "hunter2-synthetic" not in repr(log.mock_calls)


@pytest.mark.asyncio
async def test_listener_without_a_retry_limit_outlives_a_long_outage(monkeypatch):
    manager = connection_manager.ConnectionManager(
        max_redis_retries=None, retry_base_seconds=0.001, retry_cap_seconds=0.002
    )
    attempts = []
    recovered = asyncio.Event()

    async def listener():
        attempts.append(1)
        if len(attempts) <= 2000:
            raise RedisConnectionError("synthetic outage")
        recovered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(manager, "_redis_listener", listener)
    monkeypatch.setattr(connection_manager, "log", Mock())
    await manager.start_listener()
    try:
        # 2,000 attempts would also overflow an uncapped 2 ** attempt backoff.
        await asyncio.wait_for(recovered.wait(), timeout=20)
        assert manager.listener_failure is None
        assert manager.pubsub_task is not None
    finally:
        await manager.stop_listener()


def test_the_served_manager_retries_without_a_limit():
    assert connection_manager.manager.max_redis_retries is None


class _StopLoop(Exception):
    pass


def _drive_price_stream(monkeypatch, *, broadcast, alerts, cycles):
    """Run price_stream_task for a fixed number of cycles without waiting."""
    monkeypatch.setattr(
        price_stream,
        "fetch_and_update_prices",
        AsyncMock(return_value=[{"symbol": "BTCUSDT", "price": 1}]),
    )
    monkeypatch.setattr(price_stream, "CURRENT_PRICES", {"BTCUSDT": {"price": 1}})
    service = Mock()
    service.check_alerts = Mock(side_effect=alerts)
    monkeypatch.setattr(price_stream, "get_alerts_service", lambda: service)
    monkeypatch.setattr(price_stream.manager, "broadcast", broadcast)
    sleep = AsyncMock(side_effect=[None] * (cycles - 1) + [_StopLoop()])
    monkeypatch.setattr(price_stream.asyncio, "sleep", sleep)
    return price_stream.price_stream_task()


def _alert():
    return Mock(
        id="a1",
        symbol="BTCUSDT",
        alert_type="above",
        target_value=1,
        message="hit",
        triggered_at=None,
    )


@pytest.mark.asyncio
async def test_price_stream_resumes_and_keeps_a_triggered_alert(monkeypatch):
    sent = []
    outcomes = iter([RedisConnectionError("down")])

    async def broadcast(message):
        failure = next(outcomes, None)
        if failure is not None:
            raise failure
        sent.append(message["type"])

    task = _drive_price_stream(
        monkeypatch, broadcast=broadcast, alerts=[[_alert()], []], cycles=2
    )
    with pytest.raises(_StopLoop):
        await task

    # The alert fired while Redis was down and is delivered once, afterwards.
    assert sent == ["price_update", "alert_triggered"]


@pytest.mark.asyncio
async def test_price_stream_does_not_hide_programming_errors(monkeypatch):
    broadcast = AsyncMock(side_effect=TypeError("not JSON serialisable"))
    task = _drive_price_stream(
        monkeypatch, broadcast=broadcast, alerts=[[], []], cycles=2
    )
    with pytest.raises(TypeError):
        await task
