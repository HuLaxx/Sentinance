"""
Sentinance API - Main Entry Point

This is the FastAPI application that serves as the back for Sentinance.
It provides REST endpoints for prices, predictions, and WebSocket for real-time streaming.
"""

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
import structlog
from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from google.api_core.exceptions import GoogleAPICallError, RetryError
from google.auth.exceptions import GoogleAuthError
from pydantic import BaseModel, Field
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

# These read no environment at import time, so they can precede load_dotenv().
from http_metrics import RequestMetricsMiddleware
from runtime_metrics import (
    freeze_startup_heap,
    install_gc_pause_metrics,
    monitor_event_loop_lag,
)

# Project modules may read environment variables during import.
# Keep dotenv initialization before importing these modules.
load_dotenv()

from core.redis import close_redis, init_redis  # noqa: E402
from managers.connection_manager import manager  # noqa: E402
from readiness import probe_readiness  # noqa: E402
from security_policy import (  # noqa: E402
    allowed_browser_origins,
    trusted_http_hosts,
    websocket_origin_allowed,
)
from services.price_stream import (  # noqa: E402
    CURRENT_PRICES,
    MAX_HISTORY_POINTS,
    PRICE_HISTORY,
    fetch_and_update_prices,
    price_stream_task,
)

# ============================================
# LOGGING SETUP
# ============================================
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer(),
    ]
)
log = structlog.get_logger()


# ============================================
# LIFESPAN - Startup & Shutdown
# ============================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs at application startup and shutdown."""
    log.info("Starting Sentinance API...")

    # 1. Initialize Redis
    try:
        await init_redis()
    except (RedisError, OSError) as exc:
        log.warning("redis_init_failed_running_in_degraded_mode", error=str(exc))

    # 2. Start WebSocket Manager Listener (Redis Sub)
    await manager.start_listener()

    # Event-loop lag shows anything that blocks request handling.
    lag_task = asyncio.create_task(monitor_event_loop_lag())

    # 3. Start background price fetching & publishing. Benchmarks and offline
    # runs can switch it off so outbound exchange calls do not add noise.
    stream_task = None
    if os.getenv("SENTINANCE_PRICE_STREAM_ENABLED", "1") != "0":
        stream_task = asyncio.create_task(price_stream_task())
        log.info("Price streaming service started")
    else:
        log.info("price_stream_disabled", reason="SENTINANCE_PRICE_STREAM_ENABLED=0")

    # 4. Open the database pool before traffic arrives, so the first burst
    # does not pay for connection set-up (docs/P5_API_LATENCY_BENCHMARK.md).
    if os.getenv("DB_POOL_WARM", "1") != "0":
        from database import warm_pool

        try:
            warmed = await warm_pool()
            log.info("db_pool_warmed", connections=warmed)
        except (SQLAlchemyError, OSError, TimeoutError) as exc:
            log.warning("db_pool_warm_failed", error=type(exc).__name__)

    # 5. Exclude the import-time heap from full GC scans (see runtime_metrics).
    if os.getenv("SENTINANCE_GC_FREEZE", "1") != "0":
        freeze_startup_heap()

    yield

    # Shutdown
    lag_task.cancel()
    if stream_task is not None:
        stream_task.cancel()
    await manager.stop_listener()
    await close_redis()
    log.info("Shutting down Sentinance API...")


# ============================================
# CREATE FASTAPI APP
# ============================================
app = FastAPI(
    title="Sentinance API",
    description="Real-Time Crypto Market Intelligence Platform",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Include routers
from routers.auth_router import router as auth_router  # noqa: E402
from routers.forecast_evidence_router import router as forecast_evidence_router  # noqa: E402
from routers.market_event_router import router as market_event_router  # noqa: E402

app.include_router(auth_router)
app.include_router(market_event_router)
app.include_router(forecast_evidence_router)


# ============================================
# CORS MIDDLEWARE
# ============================================

# Reject wildcard, malformed and non-HTTPS production browser origins.
_allowed_origins = allowed_browser_origins(os.environ)
_allowed_hosts = trusted_http_hosts(os.environ)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_allowed_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=3600,
)
# The outer middleware checks the Host before route execution. Host is not
# inferred from X-Forwarded-Host or other untrusted browser headers.
if _allowed_hosts is not None:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(_allowed_hosts))

# Added last, so it is the outermost user middleware: the latency it records
# includes host checks and CORS, and rejected requests are counted too.
app.add_middleware(RequestMetricsMiddleware)

# GC pause histogram, to explain latency stalls.
install_gc_pause_metrics()


# ============================================
# WEBSOCKET ENDPOINT
# ============================================
@app.websocket("/ws/prices")
async def websocket_prices(websocket: WebSocket):
    """
    WebSocket endpoint for real-time price streaming.
    Now backed by Redis Pub/Sub for horizontal scaling.
    """
    # WebSocket handshakes are NOT protected by HTTP CORS middleware.
    # Reject untrusted or absent browser Origin before accepting a socket.
    if not websocket_origin_allowed(websocket.headers.get("origin"), _allowed_origins):
        await websocket.close(code=1008, reason="Untrusted WebSocket origin")
        return

    await manager.connect(websocket)
    try:
        # Clean up even if the initial price provider or send fails.
        if CURRENT_PRICES:
            await websocket.send_json(
                {"type": "initial", "prices": list(CURRENT_PRICES.values())}
            )
        else:
            prices = await fetch_and_update_prices()
            await websocket.send_json({"type": "initial", "prices": prices})

        while True:
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(websocket)


# ============================================
# HEALTH CHECK ENDPOINTS
# ============================================
@app.get("/health")
async def health():
    """Basic health check"""
    return {
        "status": "ok",
        "service": "sentinance-api",
        "websocket_connections": len(manager.active_connections),
    }


@app.get("/health/live")
async def liveness():
    return {"status": "alive"}


@app.get("/health/ready")
async def readiness():
    from fastapi.responses import JSONResponse

    status = await probe_readiness()
    if not status["ready"]:
        return JSONResponse(status_code=503, content=status)
    return status


# Kubernetes-style health checks (aliases for container orchestration)
@app.get("/healthz")
async def healthz():
    """Kubernetes liveness probe endpoint."""
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    """Kubernetes readiness alias; mirrors dependency-aware /health/ready."""
    return await readiness()


# ============================================
# PROMETHEUS METRICS
# ============================================
try:
    from fastapi.responses import Response

    from metrics import get_metrics

    @app.get("/metrics")
    async def prometheus_metrics():
        """Prometheus metrics endpoint for monitoring."""
        content, content_type = get_metrics()
        return Response(content=content, media_type=content_type)
except ImportError:
    pass


# ============================================
# PRICE ENDPOINTS (REST)
# ============================================


@app.get("/api/prices/{symbol}")
async def get_price(symbol: str):
    """Get the latest price for a symbol."""
    symbol_upper = symbol.upper()
    if symbol_upper not in CURRENT_PRICES:
        raise HTTPException(status_code=404, detail=f"Symbol {symbol} not found")
    return CURRENT_PRICES[symbol_upper]


@app.get("/api/prices")
async def list_prices():
    """Get prices for all supported symbols."""
    return {"prices": list(CURRENT_PRICES.values())}


@app.get("/api/prices/{symbol}/history")
async def get_price_history(
    symbol: str,
    limit: int = Query(
        default=50, ge=1, le=500, description="Number of history points to return"
    ),
):
    """Get historical prices for a symbol."""
    symbol_upper = symbol.upper()

    if symbol_upper not in PRICE_HISTORY:
        return {"symbol": symbol_upper, "history": [], "count": 0}

    history = PRICE_HISTORY[symbol_upper][-min(limit, MAX_HISTORY_POINTS) :]
    return {
        "symbol": symbol_upper,
        "history": history,
        "count": len(history),
    }


# ============================================
# AI CHAT ENDPOINTS
# ============================================

from ai_chat import get_ai_response, get_suggested_questions  # noqa: E402
from auth import TokenPayload  # noqa: E402
from dependencies import get_current_user, get_current_user_optional  # noqa: E402

# Import LangGraph agent
try:
    from agent import run_agent

    AGENT_AVAILABLE = True
except ImportError:
    AGENT_AVAILABLE = False
    log.warning("agent_not_available", message="LangGraph agent not loaded")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = Field(default_factory=list)
    use_agent: bool = True


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """AI Chat endpoint."""
    from datetime import UTC, datetime

    if request.use_agent and AGENT_AVAILABLE:
        try:
            agent_result = await run_agent(request.message)
            return {
                "role": "assistant",
                "content": agent_result.get("analysis", ""),
                "metadata": {
                    "model": "langgraph-agent",
                    # The agent returns coverage of measured inputs, not a
                    # calibrated likelihood that its interpretation is correct.
                    "confidence": None,
                    "evidence_coverage": agent_result.get("confidence"),
                    "confidence_kind": "not_calibrated",
                    "source_type": "agent_interpretation",
                    "is_mock": False,
                    "plan": agent_result.get("plan", []),
                    "timestamp": agent_result.get("timestamp")
                    or datetime.now(UTC).isoformat(),
                },
            }
        except (
            httpx.HTTPError,
            GoogleAPICallError,
            RetryError,
            GoogleAuthError,
            TimeoutError,
        ) as e:
            log.error("agent_provider_failed", error=str(e))

    try:
        from enhanced_ai import chat_with_ai

        ai_response = await chat_with_ai(
            message=request.message,
            current_prices=CURRENT_PRICES,
            price_history=PRICE_HISTORY,
        )

        if not ai_response.get("error"):
            return {
                "role": "assistant",
                "content": ai_response["content"],
                "metadata": {
                    "model": ai_response.get("model"),
                    "confidence": None,
                    "confidence_kind": "not_calibrated",
                    "source_type": "llm_generated",
                    "is_mock": False,
                    "context_used": ai_response.get("context_used", False),
                    "data_sources": ai_response.get("data_sources", []),
                    "timestamp": datetime.now(UTC).isoformat(),
                },
            }

        log.warning("enhanced_ai_unavailable_using_sample_fallback")
    except (
        httpx.HTTPError,
        GoogleAPICallError,
        RetryError,
        GoogleAuthError,
        TimeoutError,
        ImportError,
    ) as e:
        log.error("enhanced_ai_provider_failed", error=str(e))

    mock = get_ai_response(request.message, CURRENT_PRICES)
    metadata = dict(mock.get("metadata") or {})
    # The fallback is synthetic even if it includes a real-looking number.
    metadata.update(
        {
            "model": "mock",
            "source_type": "synthetic",
            "is_mock": True,
            "confidence": None,
            "confidence_kind": "not_calibrated",
        }
    )
    return {
        "role": mock.get("role", "assistant"),
        "content": mock.get("content", ""),
        "metadata": metadata,
    }


@app.get("/api/chat/suggestions")
async def chat_suggestions():
    return {"suggestions": get_suggested_questions()}


# ============================================
# ALERTS ENDPOINTS
# ============================================
from alerts_service import CreateAlertRequest, get_alerts_service  # noqa: E402


@app.post("/api/alerts")
async def create_alert(
    request: CreateAlertRequest,
    user: Annotated[TokenPayload | None, Depends(get_current_user_optional)],
):
    service = get_alerts_service()
    user_id = user.sub if user else "anonymous"
    alert = service.create_alert(
        user_id=user_id,
        symbol=request.symbol,
        alert_type=request.alert_type,
        target_value=request.target_value,
        message=request.message,
    )
    return alert


@app.get("/api/alerts")
async def list_alerts(user: Annotated[TokenPayload, Depends(get_current_user)]):
    service = get_alerts_service()
    alerts = service.get_alerts(user_id=user.sub)
    return {"alerts": [a.model_dump() for a in alerts]}


@app.get("/api/alerts/active")
async def list_active_alerts(user: Annotated[TokenPayload, Depends(get_current_user)]):
    service = get_alerts_service()
    alerts = service.get_active_alerts()
    alerts = [a for a in alerts if a.user_id == user.sub]
    return {"alerts": [a.model_dump() for a in alerts]}


@app.delete("/api/alerts/{alert_id}")
async def delete_alert(
    alert_id: str, user: Annotated[TokenPayload, Depends(get_current_user)]
):
    service = get_alerts_service()
    user_alerts = service.get_alerts(user_id=user.sub)
    if not any(a.id == alert_id for a in user_alerts):
        raise HTTPException(status_code=403, detail="Not authorized")
    success = service.delete_alert(alert_id)
    if not success:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"message": "Alert deleted", "id": alert_id}


# ============================================
# NEWS & STATS ENDPOINTS
# ============================================
try:
    from news_scraper import get_latest_news, get_news_by_topic

    @app.get("/api/news")
    async def list_news(limit: int = 20):
        news = await get_latest_news(limit=min(limit, 50))
        return {"news": news, "count": len(news)}

    @app.get("/api/news/{topic}")
    async def news_by_topic(topic: str, limit: int = 10):
        news = await get_news_by_topic(topic, limit=min(limit, 20))
        return {"topic": topic, "news": news, "count": len(news)}
except ImportError:
    pass

try:
    from market_stats import calculate_market_stats, get_top_movers

    @app.get("/api/stats")
    async def market_statistics():
        stats = calculate_market_stats(CURRENT_PRICES)
        return stats.to_dict()

    @app.get("/api/stats/movers")
    async def top_movers(limit: int = 5):
        movers = get_top_movers(CURRENT_PRICES, limit=min(limit, 10))
        return movers
except ImportError:
    pass


# ============================================
# TECHNICAL INDICATORS ENDPOINTS
# ============================================
try:
    from indicators import calculate_all_indicators
    from predictor import generate_prediction

    @app.get("/api/indicators/{symbol}")
    async def get_indicators(symbol: str):
        symbol_upper = symbol.upper()
        history = PRICE_HISTORY.get(symbol_upper, [])
        prices = [h["price"] for h in history]
        if not prices:
            prices = [CURRENT_PRICES.get(symbol_upper, {}).get("price", 0)]

        indicators = calculate_all_indicators(symbol_upper, prices)
        return indicators.to_dict()

    @app.get("/api/predict/{symbol}")
    async def get_prediction(
        symbol: str, horizon: str = "24h", model: str = "ensemble"
    ):
        symbol_upper = symbol.upper()
        history = PRICE_HISTORY.get(symbol_upper, [])
        prices = [h["price"] for h in history]
        current = CURRENT_PRICES.get(symbol_upper, {}).get("price", 0)

        horizon_seconds = {
            "1h": 60 * 60,
            "24h": 24 * 60 * 60,
            "7d": 7 * 24 * 60 * 60,
        }
        if horizon not in horizon_seconds:
            raise HTTPException(status_code=400, detail="Invalid horizon")

        if not prices:
            prices = [current] if current else [0]

        prediction = generate_prediction(symbol_upper, prices, current, horizon, model)
        return prediction.to_dict()

except ImportError:
    pass


# ============================================
# ROOT ENDPOINT
# ============================================
@app.get("/")
async def root():
    return {
        "name": "Sentinance API",
        "version": "0.1.0",
        "docs": "/docs",
        "websocket": "/ws/prices",
        "chat": "/api/chat",
        "alerts": "/api/alerts",
        "news": "/api/news",
        "health": "/health",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
