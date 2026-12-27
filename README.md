<div align="center">

<a href="https://sentinance.vercel.app" title="Open Sentinance">
  <img src="docs/assets/signal-atlas-hero.svg" width="100%" alt="Sentinance: a market observatory with radar sweeps and signal traces" />
</a>

# Sentinance

Crypto market intelligence: live prices from several exchanges, indicators and forecasts on top, and an agent that answers questions with citations to the data it used.

[Live demo](https://sentinance.vercel.app) · [Run it locally](#run-it-locally) · [Architecture decisions](docs/adr) · [API](docs/API.md)

</div>

## What it does

Price feeds are noisy, and once you add indicators, forecasts and an LLM on top, it gets hard to tell what's measured and what's a guess. Sentinance keeps those apart. Prices come from exchanges. Indicators and forecasts come from models. Commentary comes from the agent, and every answer says which data it was based on.

<img src="docs/assets/signal-architecture.svg" width="100%" alt="Exchange connectors feed aggregation, FastAPI and Next.js, with optional AI and ML services" />

| Stage | What happens | Code |
|---|---|---|
| Capture | Connectors pull prices from several exchanges, and trades are published to Kafka. A durable worker writes them to PostgreSQL, and a replay rebuilds the same state. | [multi-exchange](apps/api/multi_exchange.py) · [durable ingestion](apps/api/durable_price_ingestion.py) |
| Analyse | Technical indicators, anomaly detection and forecasts, checked against naive baselines | [indicators](apps/api/indicators.py) · [forecasts](apps/api/forecast_model.py) |
| Reason | A LangGraph agent with retrieval over market news in Qdrant | [agent](apps/api/agent.py) · [RAG service](apps/api/rag_service.py) |
| Show | Next.js dashboard with live updates over WebSocket and SSE | [web app](apps/web/src/app) · [API](apps/api/main.py) |

## Retrieval quality

The news retrieval is checked in CI against Qdrant on a labelled set of 36 articles and 24 queries written for this repo. Dense retrieval (BGE-small) against a BM25 keyword baseline:

| | Dense | BM25 |
|---|---:|---:|
| Recall@5 | 0.979 | 0.896 |
| MRR@10 | 0.979 | 0.755 |
| Hit@1 | 0.958 | 0.625 |

A search takes 8.7 ms at p50 and 13.5 ms at p95. The build fails if recall@5 or MRR drops below 0.90. Details are in [docs/RAG_RETRIEVAL_EVAL.md](docs/RAG_RETRIEVAL_EVAL.md).

## Stack

| Layer | |
|---|---|
| Frontend | Next.js 16, React, TypeScript, Tailwind CSS |
| API | Python, FastAPI, WebSocket, SSE |
| Data | Kafka, PostgreSQL, Redis, Parquet, dbt |
| ML and AI | PyTorch (LSTM), simple statistical baselines, LangGraph, Qdrant, Gemini or Groq |
| Platform | Docker, GitHub Actions, Terraform |

The LLM providers are optional. Without an API key the agent still runs: it answers from the data with deterministic citations instead of calling a model.

## Tests and CI

CI runs the API test suite and the web tests and build on every push. Further workflows cover:

- Kafka to PostgreSQL ingestion with crash-and-replay tests against a real broker
- dbt snapshot builds
- forecast evaluation against baselines
- a golden-question evaluation of the agent
- a Chromium test of the dashboard
- a Redis restart test
- Terraform review

## Run it locally

You need Python 3.10+, Node 20+, and Docker if you want Kafka and Postgres.

```bash
git clone https://github.com/HuLaxx/Sentinance.git
cd Sentinance
cp .env.example .env

docker compose -f docker-compose.dev.yml up -d      # optional: Kafka, Postgres, Redis, Qdrant

cd apps/api
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# in another terminal
cd apps/web
npm install
npm run dev
```

The web app is at http://localhost:3000 and the API docs at http://localhost:8000/docs. Setup notes are in [SETUP.md](SETUP.md).

Tests:

```bash
cd apps/api && python -m pytest tests/ -q
cd apps/web && npm run test -- --run
```

## Design notes

I wrote up the main decisions as ADRs:

- [Kafka for event streaming](docs/adr/004-kafka-for-event-streaming.md)
- [Degrading gracefully when a provider is down](docs/adr/005-graceful-degradation.md)
- [LangGraph for the agent](docs/adr/002-langgraph-for-ai-agent.md)
- [LSTM forecasting](docs/adr/009-lstm-price-prediction.md)

[Data lineage](docs/data_lineage.md) and the [workflow map](docs/WORKFLOW_MAP.md) cover how data moves through the system.

## The live demo

[sentinance.vercel.app](https://sentinance.vercel.app) is the frontend. Kafka, PostgreSQL and the model services run locally and in CI, not behind the public site. The AWS Terraform in [`infra/terraform/analytics`](infra/terraform/analytics/README.md) validates but hasn't been applied.

## What's next

- Publish forecast results on a fixed evaluation window, next to the baselines.
- Host the API so the public demo shows live data instead of a fallback.

Not financial advice. This is a learning project.

---

Built by [Rahul Khanke](https://portfolio.hulax.uk/) · [GitHub](https://github.com/HuLaxx) · [LinkedIn](https://www.linkedin.com/in/rahulkhanke/)
