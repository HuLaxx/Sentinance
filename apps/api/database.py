"""
Database Configuration

SQLAlchemy async database setup with connection pooling.
"""

import os
from collections.abc import AsyncGenerator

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


# Create async engine with connection pooling
engine = create_async_engine(
    DATABASE_URL,
    echo=False,  # Set True for SQL logging
    pool_pre_ping=True,  # Verify connections before use
    # Overflow connections are opened under bursts and closed again when
    # returned; the latency benchmark measures that churn. Configurable so a
    # fixed-size pool (DB_MAX_OVERFLOW=0) can be compared without a code change.
    pool_size=_pool_setting("DB_POOL_SIZE", 10, minimum=1),
    max_overflow=_pool_setting("DB_MAX_OVERFLOW", 20, minimum=0),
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


async def init_db():
    """Initialize database tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db():
    """Close database connections."""
    await engine.dispose()
