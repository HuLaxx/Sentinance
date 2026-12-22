"""Pool sizing comes from the environment; the pool can be opened up front."""

import os

import pytest
from sqlalchemy.exc import SQLAlchemyError

import database
from database import DB_MAX_OVERFLOW, DB_POOL_SIZE, _pool_setting, engine, warm_pool


def test_defaults_and_blank_values(monkeypatch):
    monkeypatch.delenv("DB_POOL_SIZE", raising=False)
    assert _pool_setting("DB_POOL_SIZE", 20, minimum=1) == 20
    monkeypatch.setenv("DB_POOL_SIZE", "  ")
    assert _pool_setting("DB_POOL_SIZE", 20, minimum=1) == 20


def test_values_are_read_and_validated(monkeypatch):
    monkeypatch.setenv("DB_MAX_OVERFLOW", "5")
    assert _pool_setting("DB_MAX_OVERFLOW", 0, minimum=0) == 5
    monkeypatch.setenv("DB_POOL_SIZE", "0")
    with pytest.raises(ValueError):
        _pool_setting("DB_POOL_SIZE", 20, minimum=1)
    monkeypatch.setenv("DB_POOL_SIZE", "ten")
    with pytest.raises(ValueError):
        _pool_setting("DB_POOL_SIZE", 20, minimum=1)


def test_engine_pool_matches_the_settings():
    pool = engine.sync_engine.pool
    assert pool.size() == DB_POOL_SIZE
    assert pool._max_overflow == DB_MAX_OVERFLOW
    if "DB_POOL_SIZE" not in os.environ and "DB_MAX_OVERFLOW" not in os.environ:
        assert (DB_POOL_SIZE, DB_MAX_OVERFLOW) == (20, 0)


async def test_warm_pool_keeps_the_connections_it_opens():
    try:
        opened = await warm_pool(3)
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        pytest.skip(f"PostgreSQL at DATABASE_URL unavailable: {type(exc).__name__}")
    pool = engine.sync_engine.pool
    assert opened == 3
    assert pool.checkedin() >= 3
    assert pool.checkedout() == 0
    await engine.dispose()


async def test_warm_pool_is_capped_at_the_pool_size(monkeypatch):
    calls = []

    class FakeConnection:
        async def execute(self, statement):
            calls.append("execute")

        async def close(self):
            calls.append("close")

    class FakeEngine:
        async def connect(self):
            calls.append("connect")
            return FakeConnection()

    monkeypatch.setattr(database, "engine", FakeEngine())
    monkeypatch.setattr(database, "DB_POOL_SIZE", 2)
    assert await warm_pool(50) == 2
    # All connections are held together, then returned.
    assert calls == ["connect", "execute", "connect", "execute", "close", "close"]
    assert await warm_pool(0) == 0
