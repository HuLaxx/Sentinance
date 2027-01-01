# Sentinance: Complete Workflow & Integration Map

## 🔄 End-to-End Data Workflow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           DATA FLOW WORKFLOW                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                               │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                     1. DATA INGESTION (Real-Time)                      │  │
│  │                                                                         │  │
│  │   Binance ──┐                                                          │  │
│  │   Coinbase ─┼──► multi_exchange.py ──► fetch_all_exchanges()          │  │
│  │   Kraken ───┘         │                                                │  │
│  │                       ▼                                                │  │
│  │              calculate_vwap() ──► aggregated prices                    │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                              │                                               │
│                              ▼                                               │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                     2. EVENT STREAMING                                  │  │
│  │                                                                         │  │
│  │   kafka_producer.py ──► Kafka (KRaft) ──► kafka_consumer.py            │  │
│  │        │                     │                    │                     │  │
│  │        └──── Topic: sentinance.prices ────────────┘                     │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                              │                                               │
│         ┌────────────────────┼────────────────────┐                         │
│         ▼                    ▼                    ▼                         │
│  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐                   │
│  │ PostgreSQL  │     │    Redis    │     │   Qdrant    │                   │
│  │ (persist)   │     │  (cache)    │     │  (vectors)  │                   │
│  └──────┬──────┘     └──────┬──────┘     └──────┬──────┘                   │
│         │                   │                   │                          │
│  ┌──────┴───────────────────┴───────────────────┴──────┐                   │
│  │                3. DATA PROCESSING                     │                   │
│  │                                                       │                   │
│  │   PostgreSQL ──► dbt staging ──► dbt marts           │                   │
│  │                       │                │              │                   │
│  │              stg_prices.sql    mart_daily_metrics    │                   │
│  │                                mart_technical_ind    │                   │
│  │                                                       │                   │
│  │   Spark ──► spark_features.py ──► Feature Store      │                   │
│  │                  (PySpark)              (Feast)       │                   │
│  └───────────────────────────────────────────────────────┘                   │
│                              │                                               │
│                              ▼                                               │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                     4. ML PIPELINE                                      │  │
│  │                                                                         │  │
│  │   ┌────────────────┐  ┌────────────────┐  ┌────────────────┐          │  │
│  │   │ train_lstm.py  │  │  predictor.py  │  │ drift_detect.py│          │  │
│  │   │ (training)     │  │  (inference)   │  │ (monitoring)   │          │  │
│  │   └───────┬────────┘  └───────┬────────┘  └───────┬────────┘          │  │
│  │           │                   │                   │                    │  │
│  │           └───────────────────┼───────────────────┘                    │  │
│  │                               ▼                                        │  │
│  │                         MLflow Tracking                                 │  │
│  │                    (params, metrics, artifacts)                         │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                              │                                               │
│                              ▼                                               │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                     5. AI/RAG LAYER                                     │  │
│  │                                                                         │  │
│  │   ┌─────────────────────────────────────────────────────────────────┐ │  │
│  │   │               llm_wrapper.py (NEW!)                              │ │  │
│  │   │                                                                  │ │  │
│  │   │   User Query ──► Retrieve Historical Predictions (Qdrant)       │ │  │
│  │   │                              │                                   │ │  │
│  │   │        ┌─────────────────────┴─────────────────────┐            │ │  │
│  │   │        ▼                                           ▼            │ │  │
│  │   │   Current Context                        Historical Context     │ │  │
│  │   │   (prices, indicators)                   (past predictions)     │ │  │
│  │   │        │                                           │            │ │  │
│  │   │        └─────────────────────┬─────────────────────┘            │ │  │
│  │   │                              ▼                                   │ │  │
│  │   │                    Gemini AI / Groq                              │ │  │
│  │   │                              │                                   │ │  │
│  │   │                              ▼                                   │ │  │
│  │   │               Store Prediction ──► Update Accuracy              │ │  │
│  │   │                    (for future learning)                         │ │  │
│  │   └─────────────────────────────────────────────────────────────────┘ │  │
│  │                                                                         │  │
│  │   agent.py (LangGraph) ──► Planner ──► Researcher ──► Analyst         │  │
│  │         │                                    │                          │  │
│  │         └── Tools: get_price, indicators, order_book, news ◄──────────│  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                              │                                               │
│                              ▼                                               │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                     6. API LAYER                                        │  │
│  │                                                                         │  │
│  │   FastAPI (main.py)                                                    │  │
│  │   ├── REST Endpoints                                                   │  │
│  │   │   ├── GET /prices                                                  │  │
│  │   │   ├── POST /chat                                                   │  │
│  │   │   ├── GET /predictions/{symbol}                                    │  │
│  │   │   └── POST /alerts                                                 │  │
│  │   │                                                                     │  │
│  │   ├── WebSocket /ws/prices                                             │  │
│  │   │   └── Real-time price streaming                                    │  │
│  │   │                                                                     │  │
│  │   └── Middleware                                                       │  │
│  │       ├── CORS (restricted origins)                                    │  │
│  │       ├── Rate Limiting (Redis)                                        │  │
│  │       └── Metrics (Prometheus)                                         │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                              │                                               │
│                              ▼                                               │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                     7. FRONTEND                                         │  │
│  │                                                                         │  │
│  │   Next.js 16 (apps/web/)                                               │  │
│  │   ├── Server Components (RSC)                                          │  │
│  │   ├── Client Components (price cards, chat)                            │  │
│  │   └── WebSocket Hook (real-time updates)                               │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                                                               │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## ✅ Verified Integrations by Layer

### Layer 1: Data Sources → Ingestion
| Component | Integrated With | Status |
|-----------|----------------|--------|
| Binance API | multi_exchange.py | ✅ Live |
| Coinbase API | multi_exchange.py | ✅ Live |
| Kraken API | multi_exchange.py | ✅ Live |
| News RSS | news_scraper.py | ✅ Live |

### Layer 2: Ingestion → Storage
| Component | Integrated With | Status |
|-----------|----------------|--------|
| multi_exchange.py | Redis (cache) | ✅ Connected |
| multi_exchange.py | PostgreSQL | ✅ Connected |
| kafka_producer.py | Kafka | ✅ Configured |
| news_scraper.py | Qdrant | ✅ Connected |

### Layer 3: Storage → Processing
| Component | Integrated With | Status |
|-----------|----------------|--------|
| PostgreSQL | dbt staging | ✅ Configured |
| dbt staging | dbt marts | ✅ Configured |
| Parquet data | PySpark | ✅ Configured |
| Spark output | Feast | ✅ Configured |

### Layer 4: Processing → ML
| Component | Integrated With | Status |
|-----------|----------------|--------|
| Feature Store | LSTM training | ✅ Connected |
| LSTM model | MLflow | ✅ Logging |
| Predictions | `apps/api/drift_monitor.py` (PSI/KS drift, Page-Hinkley vs naive) and `model_registry.py` (gated promotion, rollback) | ✅ Evaluated in CI on the pinned BTCUSDT sample with injected shifts ([MLOPS_DRIFT_REGISTRY.md](MLOPS_DRIFT_REGISTRY.md)); not connected to live traffic. The older `apps/ml/drift_detection.py` is untested. |
| Model versions | A/B testing | ✅ Framework |

### Layer 5: ML → API
| Component | Integrated With | Status |
|-----------|----------------|--------|
| predictor.py | /predictions endpoint | ✅ Live |
| agent.py | /chat endpoint | ✅ Live |
| llm_wrapper.py | Historical RAG | ✅ NEW |
| indicators.py | Agent tools | ✅ Live |

### Layer 6: API → Frontend
| Component | Integrated With | Status |
|-----------|----------------|--------|
| REST endpoints | Next.js fetch | ✅ Connected |
| WebSocket | React hooks | ✅ Streaming |

---

## 🧠 RAG Historical Learning Flow (NEW)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    HISTORICAL RAG LEARNING SYSTEM                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   1. USER QUERY                                                          │
│      "What's BTC going to do in the next 24h?"                          │
│                        │                                                 │
│                        ▼                                                 │
│   2. RETRIEVE SIMILAR HISTORY (Qdrant Vector Search)                    │
│      ┌────────────────────────────────────────────────────────────┐     │
│      │  Past Prediction #1 (Similarity: 92%)                       │     │
│      │  - Query: "BTC 24h prediction"                              │     │
│      │  - Predicted: BULLISH at $94,500                            │     │
│      │  - Actual: BULLISH at $95,200                               │     │
│      │  - Accuracy: 87%                                            │     │
│      ├────────────────────────────────────────────────────────────┤     │
│      │  Past Prediction #2 (Similarity: 85%)                       │     │
│      │  - Query: "Short term BTC outlook"                          │     │
│      │  - Predicted: BEARISH at $93,000                            │     │
│      │  - Actual: BULLISH at $96,000                               │     │
│      │  - Accuracy: 32%                                            │     │
│      └────────────────────────────────────────────────────────────┘     │
│                        │                                                 │
│                        ▼                                                 │
│   3. COMBINE CONTEXT                                                     │
│      ┌─────────────────────────────────────────────────────────────┐    │
│      │  CURRENT DATA           │  HISTORICAL CONTEXT              │    │
│      │  - Price: $97,500       │  - Index avg accuracy: 72%       │    │
│      │  - RSI: 65              │  - Similar predictions: 5        │    │
│      │  - MACD: bullish        │  - Success patterns: [...]       │    │
│      │  - Volume: high         │  - Failed patterns: [...]        │    │
│      └─────────────────────────────────────────────────────────────┘    │
│                        │                                                 │
│                        ▼                                                 │
│   4. LLM REASONING (Gemini/Groq with fallback)                          │
│      "Based on current indicators AND historical accuracy,               │
│       I predict BULLISH with 75% confidence..."                          │
│                        │                                                 │
│                        ▼                                                 │
│   5. STORE NEW PREDICTION                                                │
│      ┌────────────────────────────────────────────────────────────┐     │
│      │  ID: abc123                                                 │     │
│      │  Symbol: BTCUSDT                                            │     │
│      │  Predicted: BULLISH at $99,000                              │     │
│      │  Confidence: 75%                                            │     │
│      │  Timestamp: 2026-01-24T01:30:00Z                            │     │
│      │  Status: PENDING VERIFICATION                               │     │
│      └────────────────────────────────────────────────────────────┘     │
│                        │                                                 │
│                        ▼                                                 │
│   6. LATER: VERIFY & LEARN                                               │
│      After 24h, actual price recorded:                                   │
│      - Actual: BULLISH at $98,500                                        │
│      - Accuracy calculated: 83%                                          │
│      - Index accuracy updated: 73% → 74%                                 │
│      - Stored for future retrieval                                       │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Per-Index Historical Memory

Each crypto/index maintains its own learning profile:

| Index | Collection | Metrics Tracked |
|-------|------------|-----------------|
| BTCUSDT | sentinance_history | predictions, accuracy, patterns |
| ETHUSDT | sentinance_history | predictions, accuracy, patterns |
| SOLUSDT | sentinance_history | predictions, accuracy, patterns |
| ^GSPC | sentinance_history | predictions, accuracy, patterns |
| ^NSEI | sentinance_history | predictions, accuracy, patterns |

---

## 🔧 Key Integration Points

### 1. Real-Time Price → Agent → RAG
```python
# In agent.py researcher_node():
from multi_exchange import fetch_binance_prices
from llm_wrapper import chat_with_history

# Fetch real prices
prices = await fetch_binance_prices(client)

# Chat with historical context
response = await chat_with_history(
    symbol="BTCUSDT",
    query=user_query,
    current_context={"prices": prices, "indicators": indicators}
)
```

### 2. Prediction → Verify → Learn
```python
# After actual outcome is known:
from llm_wrapper import get_llm_wrapper

wrapper = get_llm_wrapper()
await wrapper.verify_prediction(
    prediction_id="abc123",
    actual_price=98500
)
# Index accuracy automatically updated
```

### 3. Feature Store → Training
```python
# In train_lstm.py:
from apps.feature_store.feature_store import get_feature_service

service = get_feature_service()
features = service.get_online_features(
    feature_refs=["price_features:close_price", "technical_indicators:rsi_14"],
    entity_rows=[{"symbol": "BTCUSDT"}]
)
```
