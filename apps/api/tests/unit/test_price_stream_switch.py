"""The background exchange poller can be switched off for benchmarks."""

import asyncio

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

    monkeypatch.setenv("SENTINANCE_PRICE_STREAM_ENABLED", "0")
    with TestClient(main.app) as client:
        assert client.get("/health/live").status_code == 200
    assert started == []

    monkeypatch.delenv("SENTINANCE_PRICE_STREAM_ENABLED")
    with TestClient(main.app) as client:
        assert client.get("/health/live").status_code == 200
    assert started == [1]
