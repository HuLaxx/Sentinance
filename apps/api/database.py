"""
Database Configuration

SQLAlchemy async database setup with connection pooling.
"""

import asyncio
import os
from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from runtime_metrics import count_new_db_connections


def normalize_async_database_url(raw_url: str) -> str:
    """Use the asyncpg dialect for configured PostgreSQL URLs.

    CI and hosted providers commonly supply `postgresql://` or `postgres://`
    even though SQLAlchemy's async engine requires an explicit async driver.
    Reject unsupported drivers rather than accidentally loading psycopg2.
    """
    url = make_url(raw_url)
    if url.drivername in ("postgresql", "postgres", "postgresql+asyncpg"):
        return url.set(drivername="postgresql+asyncpg").render_as_string(
            hide_password=False
        )
    raise ValueError("Sentinance requires a PostgreSQL URL with the asyncpg driver")


def _pool_setting(name: str, default: int, *, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


# Database URL from environment, with explicit async dialect normalization.
DATABASE_URL = normalize_async_database_url(
    os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://sentinance:password@localhost:5432/sentinance",
    )
)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""


# A fixed-size pool, opened before traffic by warm_pool(). The previous
# 10 + 20 overflow opened connections in the middle of bursts and closed them
# again on return. In the latency benchmark every burst then paid for
# connection set-up on the event loop: a ~0.6 s stall the first time
# concurrency rose, and continued churn with overflow (see
# docs/P5_API_LATENCY_BENCHMARK.md). Both values remain configurable.
DB_POOL_SIZE = _pool_setting("DB_POOL_SIZE", 20, minimum=1)
DB_MAX_OVERFLOW = _pool_setting("DB_MAX_OVERFLOW", 0, minimum=0)

engine = create_async_engine(
    DATABASE_URL,
    echo=False,  # Set True for SQL logging
    pool_pre_ping=True,  # Verify connections before use
    pool_size=DB_POOL_SIZE,
    max_overflow=DB_MAX_OVERFLOW,
)

# Count new connections so pool churn under bursts shows in /metrics.
count_new_db_connections(engine)

# Session factory
async_session = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency to get database session."""
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()


async def warm_pool(count: int | None = None, timeout_s: float = 10.0) -> int:
    """Open up to ``count`` pooled connections now, before serving traffic.

    Connections are opened one after another and held together, so the pool
    keeps them all. The count is capped at the pool size, because overflow
    connections would be closed again on return.
    """
    target = min(DB_POOL_SIZE if count is None else count, DB_POOL_SIZE)
    connections = []
    try:
        async with asyncio.timeout(timeout_s):
            for _ in range(max(0, target)):
                connection = await engine.connect()
                connections.append(connection)
                await connection.execute(text("SELECT 1"))
    finally:
        for connection in connections:
            await connection.close()
    return len(connections)


async def init_db():
    """Initialize database tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db():
    """Close database connections."""
    await engine.dispose()
