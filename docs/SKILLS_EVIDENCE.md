# Skills evidence map

This table lists each skill, where it lives in the code, and the proof for it.
**verified** means a linked CI run exercised the skill and passed.
**implemented** means the code exists but no CI run proves it end to end.
**planned** means it is on the backlog. Every dataset here is **synthetic** or
a fixture unless stated otherwise. Nothing here runs in a hosted production
environment.

| Skill | Where in the code | Evidence | Status |
| --- | --- | --- | --- |
| Streaming: Spark Structured Streaming over Kafka (event time, watermarks, late data, dedup, exactly-once file sink, quarantine) | [`apps/spark/price_stream_ohlcv.py`](../apps/spark/price_stream_ohlcv.py), [tests](../apps/spark/tests), [design and results](P1_SPARK_STREAMING_OHLCV.md) | [Run 47740140019](https://github.com/HuLaxx/Sentinance/actions/runs/47740140019): 42/42 tests against a real Kafka 3.9.1 broker, covering late-tick drop, restart from checkpoint with no duplicate bars, and poison-record quarantine. Output matches an independent reference model exactly. | verified |
| Streaming throughput measurement | [`apps/spark/benchmark_streaming.py`](../apps/spark/benchmark_streaming.py) | Same run: 100,010 synthetic events, 170/170 bars reconciled, 0 watermark drops. Steady state 5,484 events/s; 20k-event micro-batch p50/p95 3.2/8.9 s on 4 vCPU `local[*]` (noisy: repeat run [47740775495](https://github.com/HuLaxx/Sentinance/actions/runs/47740775495) reconciled again at 8,689 events/s). An unkeyed diagnostic dropped 15,734 rows through partition skew. | verified (CI runner, synthetic) |
| Kafka durable ingestion (acks=all, manual commits, idempotent Postgres sink, crash replay) | [`apps/api/kafka_consumer.py`](../apps/api/kafka_consumer.py), [`durable_price_ingestion.py`](../apps/api/durable_price_ingestion.py), [ledger doc](P1_DURABLE_PRICE_LEDGER.md) | [P1 Durable Kafka PostgreSQL run 45094158897](https://github.com/HuLaxx/Sentinance/actions/runs/45094158897): real Kafka and Postgres, crash after store and before commit, then replay leaves one row | verified |
| Versioned event contract | [`apps/api/price_event_contract.py`](../apps/api/price_event_contract.py) | Unit tests in the API suite, plus Spark parity tests (30 cases) in run 47740140019 | verified |
| Parquet data lake (raw/validated/curated, checksums) | [`apps/api/price_lake.py`](../apps/api/price_lake.py), [doc](P1_PARQUET_LAKE.md) | `test_price_lake_parquet.py` in run 45094158897 | verified |
| dbt models and snapshots | [`apps/dbt`](../apps/dbt) | [P2 Snapshot dbt run 45094159014](https://github.com/HuLaxx/Sentinance/actions/runs/45094159014) | verified |
| Forecast evaluation against naive baselines (MAE/RMSE, held-out, bootstrap) | [`apps/api/forecast_quality.py`](../apps/api/forecast_quality.py), [doc](P2_FORECAST_QUALITY.md) | [P2 Forecast evaluation run 45094158989](https://github.com/HuLaxx/Sentinance/actions/runs/45094158989) | verified (synthetic fixture) |
| RAG retrieval evaluation (Qdrant, recall@k, MRR, BM25 baseline, CI floors) | [`apps/api/evals/rag_retrieval_eval.py`](../apps/api/evals/rag_retrieval_eval.py), [doc](RAG_RETRIEVAL_EVAL.md) | CI job "RAG Retrieval Evaluation (Qdrant)", in [CI run 45243784636](https://github.com/HuLaxx/Sentinance/actions/runs/45243784636) on `main`: recall@5 0.979, MRR@10 0.979 | verified (synthetic corpus) |
| LLM agent evaluation (deterministic golden test, cited evidence) | [`apps/api/agent_golden_evaluation.py`](../apps/api/agent_golden_evaluation.py), [doc](P3_GOLDEN_AGENT_EVAL.md) | [P3 agent golden run 45094159016](https://github.com/HuLaxx/Sentinance/actions/runs/45094159016). It makes no LLM calls. | verified (deterministic only) |
| Browser acceptance (Playwright, fixture and tamper) | [`apps/web/e2e`](../apps/web/e2e), [doc](P3_BROWSER_ACCEPTANCE.md) | [P3 browser evidence run 45722356277](https://github.com/HuLaxx/Sentinance/actions/runs/45722356277) | verified |
| Terraform (S3/Glue/Athena analytics module) | [`infra/terraform/analytics`](../infra/terraform/analytics) | [P4 Terraform review run 45094158884](https://github.com/HuLaxx/Sentinance/actions/runs/45094158884): `fmt`, `init -backend=false` and `validate` only. No AWS resources are created. | implemented (offline validation) |
| Redis pub/sub across processes and restarts | [`apps/api/tests/integration`](../apps/api/tests/integration) | [Redis cross-process restart run 45094158890](https://github.com/HuLaxx/Sentinance/actions/runs/45094158890) | verified |
| LSTM walk-forward backtest vs naive baseline | [`apps/ml/lstm_model.py`](../apps/ml/lstm_model.py) | No CI evidence yet (backlog item 2) | implemented (not evaluated) |
| AWS via LocalStack (Kinesis/S3/Lambda) | — | Backlog item 3 | planned |
| Kubernetes deploy to kind in CI | [`infra/k8s`](../infra/k8s) manifests only | Backlog item 4 | planned |
| API latency benchmark (p50/p95/p99) | — | Backlog item 5 | planned |
