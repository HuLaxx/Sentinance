import os
import socket

import redis.asyncio as redis
import structlog
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError

log = structlog.get_logger()

# A host can disappear without closing its sockets (node loss, a deleted pod).
# An idle Pub/Sub listener would then wait on the dead connection for ever, so
# the kernel probes it and gives up after about 20 seconds. The names differ by
# platform; missing ones fall back to the system default.
_DEAD_PEER_OPTIONS = {
    getattr(socket, name): value
    for name, value in (
        ("TCP_KEEPIDLE", 10),
        ("TCP_KEEPINTVL", 5),
        ("TCP_KEEPCNT", 2),
        # Milliseconds that sent data may stay unacknowledged, e.g. a publish.
        ("TCP_USER_TIMEOUT", 20_000),
    )
    if hasattr(socket, name)
}

# Global Redis client
_redis_client: redis.Redis | None = None


async def init_redis() -> None:
    """Initialize the global Redis client and check that Redis answers.

    The client is kept even when the check fails. It reconnects on each
    command, so an API that started before Redis recovers once Redis is up.
    """
    global _redis_client
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6380/0")
    try:
        client = redis.from_url(
            redis_url,
            encoding="utf-8",
            decode_responses=True,
            # After a Redis restart every pooled connection is stale and would
            # fail one command each. One immediate retry reconnects instead.
            retry=Retry(NoBackoff(), 1),
            retry_on_error=[RedisConnectionError],
            socket_connect_timeout=5,
            socket_keepalive=True,
            socket_keepalive_options=_DEAD_PEER_OPTIONS,
        )
        _redis_client = client
        await client.ping()
        # Not the URL: it can carry a password.
        log.info("redis_connected")
    except Exception as e:
        log.error("redis_connection_failed", error=str(e))
        raise


async def close_redis() -> None:
    """Close the global Redis client."""
    global _redis_client
    if _redis_client:
        await _redis_client.close()
        log.info("redis_closed")
        _redis_client = None


def get_redis() -> redis.Redis:
    """Get the global Redis client instance."""
    if _redis_client is None:
        raise RuntimeError("Redis client not initialized. Call init_redis() first.")
    return _redis_client
