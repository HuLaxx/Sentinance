"""A minimal HTTP/1.1 keep-alive GET client on asyncio streams.

Why not httpx: after a 0.5 s server stall, the httpx 0.25 / httpcore 1.0
connection pool with 64 connections took over a second per request to
recover, while the server itself answered in ~1 ms again (checked with this
client against the same server). A load generator whose own pool collapses
under a burst reports tail latency that the server never caused, so the
benchmark uses this small client instead, in the spirit of wrk.

Scope: GET only, one request in flight per connection, ``Content-Length`` and
chunked bodies, idle connections expired before the server's keep-alive
timeout, and broken connections replaced on next use.
"""

from __future__ import annotations

import asyncio
import time
from types import TracebackType
from typing import Self
from urllib.parse import urlsplit

MAX_HEADER_BYTES = 64 * 1024


class HTTPError(Exception):
    """Transport-level failure; the class name is reported as the error kind."""


class ConnectError(HTTPError):
    pass


class ReadError(HTTPError):
    pass


class RequestTimeout(HTTPError):
    pass


class _Connection:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.reader = reader
        self.writer = writer
        self.last_used = time.monotonic()

    def close(self) -> None:
        self.writer.close()


class Http1Pool:
    def __init__(
        self,
        base_url: str,
        size: int,
        *,
        timeout_s: float = 10.0,
        keepalive_expiry_s: float = 2.0,
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError("only plain http://host[:port] base URLs are supported")
        if size < 1:
            raise ValueError("pool size must be positive")
        self.host = parts.hostname
        self.port = parts.port or 80
        self.authority = parts.netloc
        self.timeout_s = timeout_s
        self.keepalive_expiry_s = keepalive_expiry_s
        self._idle: asyncio.Queue[_Connection | None] = asyncio.Queue()
        for _ in range(size):
            self._idle.put_nowait(None)  # a slot; connected on first use
        self.connections_opened = 0

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        while not self._idle.empty():
            conn = self._idle.get_nowait()
            if conn is not None:
                conn.close()

    def _target(self, url: str) -> str:
        if url.startswith("/"):
            return url
        parts = urlsplit(url)
        if parts.netloc != self.authority:
            raise ValueError(f"{url} is not on {self.authority}")
        return (parts.path or "/") + (f"?{parts.query}" if parts.query else "")

    async def _connect(self) -> _Connection:
        try:
            reader, writer = await asyncio.open_connection(self.host, self.port)
        except OSError as exc:
            raise ConnectError(str(exc)) from exc
        self.connections_opened += 1
        return _Connection(reader, writer)

    async def get(self, url: str) -> tuple[int, bytes]:
        """GET ``url`` and return (status, body)."""
        target = self._target(url)
        conn = await self._idle.get()
        keep: _Connection | None = None
        try:
            if (
                conn is not None
                and time.monotonic() - conn.last_used > self.keepalive_expiry_s
            ):
                conn.close()
                conn = None
            if conn is None:
                conn = await asyncio.wait_for(self._connect(), self.timeout_s)
            status, body, reusable = await asyncio.wait_for(
                self._exchange(conn, target), self.timeout_s
            )
            conn.last_used = time.monotonic()
            keep = conn if reusable else None
            if keep is None:
                conn.close()
            return status, body
        except TimeoutError as exc:  # before OSError, which it subclasses
            if conn is not None:
                conn.close()
            raise RequestTimeout(f"no response within {self.timeout_s} s") from exc
        except HTTPError:
            if conn is not None:
                conn.close()
            raise
        except (OSError, asyncio.IncompleteReadError, ValueError) as exc:
            if conn is not None:
                conn.close()
            raise ReadError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            self._idle.put_nowait(keep)

    async def _exchange(
        self, conn: _Connection, target: str
    ) -> tuple[int, bytes, bool]:
        conn.writer.write(
            f"GET {target} HTTP/1.1\r\nHost: {self.authority}\r\n"
            "Accept: */*\r\nUser-Agent: sentinance-latency-bench\r\n\r\n".encode(
                "ascii"
            )
        )
        await conn.writer.drain()
        status_line = await conn.reader.readline()
        if not status_line:
            raise ReadError("connection closed before the status line")
        fields = status_line.split()
        if len(fields) < 2 or not fields[0].startswith(b"HTTP/1."):
            raise ReadError(f"bad status line {status_line[:80]!r}")
        status = int(fields[1])
        headers: dict[str, str] = {}
        size = 0
        while True:
            line = await conn.reader.readline()
            size += len(line)
            if size > MAX_HEADER_BYTES:
                raise ReadError("response headers too large")
            if line in (b"\r\n", b"\n"):
                break
            if not line:
                raise ReadError("connection closed inside the headers")
            name, _, value = line.decode("latin-1").partition(":")
            headers[name.strip().lower()] = value.strip()
        if headers.get("transfer-encoding", "").lower() == "chunked":
            body = await self._read_chunked(conn.reader)
        elif "content-length" in headers:
            body = await conn.reader.readexactly(int(headers["content-length"]))
        else:
            body = await conn.reader.read()  # delimited by connection close
            return status, body, False
        reusable = headers.get("connection", "").lower() != "close"
        return status, body, reusable

    @staticmethod
    async def _read_chunked(reader: asyncio.StreamReader) -> bytes:
        chunks: list[bytes] = []
        while True:
            size_line = await reader.readline()
            size = int(size_line.split(b";")[0].strip(), 16)
            if size == 0:
                while (await reader.readline()) not in (b"\r\n", b"\n", b""):
                    pass  # trailers
                return b"".join(chunks)
            chunks.append(await reader.readexactly(size))
            await reader.readexactly(2)  # CRLF after each chunk
