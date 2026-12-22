"""The benchmark's HTTP/1.1 client against scripted raw-socket servers."""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable

import pytest

from latency_bench.http1 import ConnectError, Http1Pool, ReadError, RequestTimeout

Handler = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


async def read_request(reader: asyncio.StreamReader) -> bytes | None:
    request_line = await reader.readline()
    if not request_line:
        return None
    while (await reader.readline()) not in (b"\r\n", b""):
        pass
    return request_line


@contextlib.asynccontextmanager
async def serve(handler: Handler) -> AsyncIterator[tuple[str, list[int]]]:
    """Run a raw TCP server; cancel its connection handlers on exit."""
    connections: list[int] = []
    tasks: set[asyncio.Task] = set()

    async def on_connect(reader, writer):
        task = asyncio.current_task()
        assert task is not None
        tasks.add(task)
        connections.append(1)
        try:
            await handler(reader, writer)
        finally:
            writer.close()

    server = await asyncio.start_server(on_connect, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", connections
    finally:
        server.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await server.wait_closed()


def response(body: bytes, status: int = 200, extra: str = "") -> bytes:
    return (
        f"HTTP/1.1 {status} OK\r\nContent-Length: {len(body)}\r\n{extra}\r\n".encode()
        + body
    )


async def keep_alive_handler(reader, writer):
    while (line := await read_request(reader)) is not None:
        path = line.split()[1]
        writer.write(response(path))
        await writer.drain()


async def test_reuses_one_connection_and_returns_bodies():
    async with (
        serve(keep_alive_handler) as (url, connections),
        Http1Pool(url, 1) as pool,
    ):
        for i in range(5):
            status, body = await pool.get(f"{url}/item/{i}?q=1")
            assert (status, body) == (200, f"/item/{i}?q=1".encode())
        assert pool.connections_opened == 1
    assert len(connections) == 1


async def test_chunked_body_and_connection_close():
    async def handler(reader, writer):
        await read_request(reader)
        writer.write(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            b"5\r\nhello\r\n6;ext=1\r\n world\r\n0\r\nX-Trailer: 1\r\n\r\n"
        )
        await writer.drain()

    async with serve(handler) as (url, _), Http1Pool(url, 1) as pool:
        assert await pool.get("/a") == (200, b"hello world")
        # The server said close, so the next request opens a new connection.
        assert await pool.get("/b") == (200, b"hello world")
        assert pool.connections_opened == 2


async def test_idle_connections_are_replaced_before_the_server_times_them_out():
    async with (
        serve(keep_alive_handler) as (url, _),
        Http1Pool(url, 1, keepalive_expiry_s=0.05) as pool,
    ):
        await pool.get("/a")
        await asyncio.sleep(0.1)
        await pool.get("/b")
        assert pool.connections_opened == 2


async def test_server_closing_mid_response_is_a_read_error_and_slot_recovers():
    calls = {"n": 0}

    async def handler(reader, writer):
        await read_request(reader)
        calls["n"] += 1
        if calls["n"] == 1:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial")
            await writer.drain()
            return  # close with 93 bytes missing
        writer.write(response(b"ok"))
        await writer.drain()

    async with serve(handler) as (url, _), Http1Pool(url, 1) as pool:
        with pytest.raises(ReadError):
            await pool.get("/x")
        assert await pool.get("/x") == (200, b"ok")


async def test_timeout_and_refused_connections():
    async def silent(reader, writer):
        await read_request(reader)
        await asyncio.sleep(1)

    async with serve(silent) as (url, _), Http1Pool(url, 1, timeout_s=0.1) as pool:
        with pytest.raises(RequestTimeout):
            await pool.get("/slow")

    dead = await asyncio.start_server(lambda r, w: None, "127.0.0.1", 0)
    port = dead.sockets[0].getsockname()[1]
    dead.close()
    await dead.wait_closed()
    async with Http1Pool(f"http://127.0.0.1:{port}", 1) as pool:
        with pytest.raises(ConnectError):
            await pool.get("/x")


async def test_garbage_status_line_is_rejected():
    async def handler(reader, writer):
        await read_request(reader)
        writer.write(b"SSH-2.0-OpenSSH\r\n\r\n")
        await writer.drain()

    async with serve(handler) as (url, _), Http1Pool(url, 1) as pool:
        with pytest.raises(ReadError):
            await pool.get("/x")


@pytest.mark.parametrize("base", ["https://example.com", "ftp://x", "nohost"])
def test_only_plain_http_base_urls(base):
    with pytest.raises(ValueError):
        Http1Pool(base, 1)


async def test_refuses_urls_for_another_host():
    async with Http1Pool("http://127.0.0.1:9", 1) as pool:
        with pytest.raises(ValueError):
            await pool.get("http://example.com/")
