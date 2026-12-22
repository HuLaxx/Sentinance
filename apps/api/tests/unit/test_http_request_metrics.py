"""Per-route request metrics: low-cardinality labels and correct statuses."""

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from http_metrics import UNMATCHED, RequestMetricsMiddleware


def instrumented_app() -> tuple[FastAPI, list[tuple[str, str, int, float]]]:
    recorded: list[tuple[str, str, int, float]] = []
    app = FastAPI()

    @app.get("/items/{item_id}")
    async def item(item_id: int) -> dict:
        return {"id": item_id}

    @app.get("/boom")
    async def boom() -> dict:
        raise RuntimeError("unhandled")

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_text("hi")
        await websocket.close()

    app.add_middleware(
        RequestMetricsMiddleware,
        recorder=lambda *args: recorded.append(args),
    )
    return app, recorded


def test_labels_use_the_route_template_not_the_raw_path():
    app, recorded = instrumented_app()
    client = TestClient(app)
    for item_id in (1, 2, 3):
        assert client.get(f"/items/{item_id}").status_code == 200
    assert client.get("/items/not-a-number").status_code == 422
    assert {r[1] for r in recorded} == {"/items/{item_id}"}
    assert [r[2] for r in recorded] == [200, 200, 200, 422]
    assert all(r[0] == "GET" and 0 < r[3] < 5 for r in recorded)


def test_unknown_paths_share_one_label():
    app, recorded = instrumented_app()
    client = TestClient(app)
    for path in ("/a", "/b/c", "/random-1234"):
        assert client.get(path).status_code == 404
    assert [(r[1], r[2]) for r in recorded] == [(UNMATCHED, 404)] * 3


def test_unhandled_exceptions_are_recorded_as_500():
    app, recorded = instrumented_app()
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/boom").status_code == 500
    assert recorded == [("GET", "/boom", 500, pytest.approx(recorded[0][3]))]


def test_websockets_are_not_counted_as_http_requests():
    app, recorded = instrumented_app()
    with TestClient(app).websocket_connect("/ws") as socket:
        assert socket.receive_text() == "hi"
    assert recorded == []


def test_main_app_exposes_request_latency_per_route():
    from main import app

    client = TestClient(app)
    assert client.get("/health/live").status_code == 200
    assert client.get("/api/prices/NOT-A-SYMBOL-XYZ").status_code == 404
    client.get("/definitely/not/a/route")
    text = client.get("/metrics").text
    assert (
        'sentinance_http_request_duration_seconds_bucket{endpoint="/health/live",'
        'le="0.0005",method="GET"}'
    ) in text
    assert (
        'sentinance_http_requests_total{endpoint="/api/prices/{symbol}",'
        'method="GET",status="404"}'
    ) in text
    assert 'endpoint="unmatched"' in text
    assert "NOT-A-SYMBOL-XYZ" not in text
