"""The background exchange poller can be switched off for benchmarks."""

import asyncio
import gc

from fastapi.testclient import TestClient


def test_price_stream_can_be_disabled_and_is_on_by_default(monkeypatch):
    import main

    started: list[int] = []

    def fake_price_stream_task():
        started.append(1)

        async def idle() -> None:
            await asyncio.sleep(3600)

        return idle()

    monkeypatch.setattr(main, "price_stream_task", fake_price_stream_task)
    monkeypatch.setenv("SENTINANCE_GC_FREEZE", "0")
    monkeypatch.setenv("DB_POOL_WARM", "0")

    monkeypatch.setenv("SENTINANCE_PRICE_STREAM_ENABLED", "0")
    with TestClient(main.app) as client:
        assert client.get("/health/live").status_code == 200
    assert started == []

    monkeypatch.delenv("SENTINANCE_PRICE_STREAM_ENABLED")
    with TestClient(main.app) as client:
        assert client.get("/health/live").status_code == 200
    assert started == [1]


def test_startup_freezes_the_import_heap_unless_disabled(monkeypatch):
    import main

    monkeypatch.setenv("SENTINANCE_PRICE_STREAM_ENABLED", "0")
    monkeypatch.setenv("DB_POOL_WARM", "0")
    try:
        monkeypatch.setenv("SENTINANCE_GC_FREEZE", "0")
        with TestClient(main.app):
            assert gc.get_freeze_count() == 0
        monkeypatch.delenv("SENTINANCE_GC_FREEZE")
        with TestClient(main.app):
            assert gc.get_freeze_count() > 1000
    finally:
        gc.unfreeze()


def test_startup_warms_the_pool_and_survives_a_database_outage(monkeypatch):
    import database
    import main

    calls: list[str] = []

    async def failing_warm_pool():
        calls.append("warm")
        raise OSError("connection refused")

    monkeypatch.setattr(database, "warm_pool", failing_warm_pool)
    monkeypatch.setenv("SENTINANCE_PRICE_STREAM_ENABLED", "0")
    monkeypatch.setenv("SENTINANCE_GC_FREEZE", "0")
    monkeypatch.delenv("DB_POOL_WARM", raising=False)
    with TestClient(main.app) as client:
        assert client.get("/health/live").status_code == 200
    assert calls == ["warm"]

    monkeypatch.setenv("DB_POOL_WARM", "0")
    with TestClient(main.app):
        pass
    assert calls == ["warm"]
