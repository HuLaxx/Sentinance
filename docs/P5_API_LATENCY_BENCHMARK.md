# P5: API latency benchmark (p50 / p95 / p99), gated in CI

**Status: COMPLETED & VERIFIED** in CI on synthetic data. These are regression
measurements of one uvicorn worker on a shared GitHub-hosted runner. They are
not production capacity figures, and nothing here is deployed.

| | |
| --- | --- |
| Code | [`apps/api/latency_bench/`](../apps/api/latency_bench) · [`http_metrics.py`](../apps/api/http_metrics.py) · [`runtime_metrics.py`](../apps/api/runtime_metrics.py) |
| Tests | `tests/unit/test_latency_*.py`, `test_http_request_metrics.py`, `test_runtime_metrics.py`, `test_evidence_graph_reuse.py`, `test_price_stream_switch.py`, `test_database_pool_settings.py` |
| Workflow | [`.github/workflows/api-latency-benchmark.yml`](../.github/workflows/api-latency-benchmark.yml), which posts its results to the PR |
| Objectives | [`apps/api/latency_bench/slo.json`](../apps/api/latency_bench/slo.json) |

## What is measured

The workflow starts the real FastAPI app under uvicorn (1 worker), with
PostgreSQL 16 and Redis 7 as service containers. It first seeds **500,000
synthetic price events** with `COPY`, then runs `VACUUM (ANALYZE)` and
`CHECKPOINT`.

| Scenario | Route | What it exercises |
| --- | --- | --- |
| `health_live` | `GET /health/live` | Framework and middleware floor, no I/O |
| `market_events` | `GET /api/v1/market-events?symbol=BTCUSDT&limit=20` | Async SQLAlchemy and asyncpg read of the latest 20 rows of one symbol (50,000 rows per symbol) |
| `forecast_evidence` | `GET /api/v1/forecast-evidence` | Sync handler in the threadpool: SHA-256 check of a pinned 47 KB report, then the offline three-node LangGraph workflow |

For each scenario, the workflow:

1. checks that one request succeeds;
2. warms up for 3 s;
3. runs open-loop steps at 50, 100, 200, 400 and 800 requests/s, 15 s each;
4. runs a 15-s closed-loop step with 16 workers to find peak throughput.

### Method

- **Open loop.** Request *i* is due at `start + i/rate`. Its latency is
  measured from the due time, not from the time it was sent. When the server
  stalls, every request that should have gone out during the stall is
  charged for the wait. This avoids *coordinated omission*: a closed-loop
  tool stops sending while it waits, so it never sees the queue it caused.
  `test_open_loop_counts_the_stall_that_closed_loop_hides` shows the
  difference against a real server with a 0.5 s stall. The open loop's p95
  exceeds 200 ms. The closed loop's p95 stays under 50 ms, although the
  closed loop also saw the stall in its maximum.
- **Percentiles** use nearest rank, so every reported p99 is a latency that
  some request actually had.
- **Reconciliation.** `/metrics` is scraped before and after every step. The
  server's own request histogram for that route must count exactly the
  responses the client received, or the gate fails. Every step in every CI
  run so far has reconciled.
- **Generator health.** Each step records how late the generator dispatched
  each request. A step whose dispatch lag p99 exceeds 10 ms is flagged, and
  a gated step with that flag fails.
- **Diagnostics per step.** Each step also records:
  - gen-2 GC pauses and their total;
  - the largest event-loop lag bucket;
  - new PostgreSQL connections;
  - its UTC window, and when its worst request was due.

  The workflow also snapshots vacuum, analyze and checkpoint statistics
  before and after the run.
- **Query plan check.** `seed.py` runs `EXPLAIN (ANALYZE, BUFFERS)` on the
  exact statement the router executes (`latest_events_statement`). It fails
  if the plan scans the table sequentially instead of using
  `ix_raw_kafka_price_symbol_time`.

## Results

Source: CI [run 51181563208](https://github.com/HuLaxx/Sentinance/actions/runs/51181563208),
commit `233043e`. Conditions:

- a GitHub-hosted runner with 4 CPUs, shared by the load generator and the
  server;
- Python 3.11, uvicorn 0.24 with 1 worker;
- synthetic data, with the exchange poller off;
- the GC heap freeze on, and a fixed 20-connection pool opened at startup.

| Scenario | Rate (rps) | p50 ms | p95 ms | p99 ms | Errors | New DB conns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `health_live` | 200 | 0.74 | 1.20 | 1.25 | 0 | 0 |
| `health_live` | 800 | 0.69 | 1.14 | 1.21 | 0 | 0 |
| `market_events` | 200 | 2.01 | 2.50 | 2.78 | 0 | 0 |
| `market_events` | 400 | 2.00 | 2.47 | 2.80 | 0 | 0 |
| `market_events` | 800 | 2.61 | 3.86 | 8.52 | 0 | 0 |
| `forecast_evidence` | 200 | 2.33 | 2.82 | 3.39 | 0 | 0 |
| `forecast_evidence` | 400 | 2.25 | 2.90 | 30.31 | 0 | 0 |

**Closed-loop peaks** (16 workers):

| Scenario | Peak (rps) | p99 |
| --- | ---: | ---: |
| `health_live` | 17,216 | 1.48 ms |
| `market_events` | 1,060 | 23.4 ms |
| `forecast_evidence` | 536 | 106.3 ms |

**Highest rate held** with 0 errors and p99 ≤ 100 ms:

| Scenario | Rate (rps) |
| --- | ---: |
| `health_live` | 800 |
| `market_events` | 800 |
| `forecast_evidence` | 400 |

`forecast_evidence` saturates at about 520 rps, which shows as a p99 of
8.0 s at 800 rps. A synchronous, CPU-bound handler is limited by one
process's GIL.

**Gate:**

| Scenario at rate | p99 | Objective | Result |
| --- | ---: | ---: | --- |
| `health_live`@200 | 1.25 ms | ≤ 25 ms | passed |
| `market_events`@200 | 2.78 ms | ≤ 60 ms | passed |
| `forecast_evidence`@100 | 4.15 ms | ≤ 60 ms | passed |

All three objectives also require 0 errors. Every step reconciled with the
server's histogram.

**Query plan** on 500,000 rows: Limit → Incremental Sort → Index Scan on
`ix_raw_kafka_price_symbol_time`, executed in 0.09 ms. COPY loaded the rows
at 73,389 rows/s.

Runner speed varies between runs: `health_live`'s closed-loop peak was 6,846
to 17,216 rps across the five runs. Compare a change against its control in
the **same** run, as below, rather than across runs.

## Controls in the same run (not gated)

Both controls rerun `market_events` at 50–800 rps on the same data, each on a
fresh server process.

| Setting | Worst open-loop step | New DB connections | Closed-loop p99 / max | Gen-2 GC pauses (closed loop) |
| --- | --- | ---: | --- | --- |
| **This PR**: freeze on, warmed fixed 20-connection pool | 800 rps: p99 8.52 ms | 0 in every step | 23.4 / 46.2 ms | 12 pauses, 12.2 ms in total |
| Previous pool: 10 + 20 overflow, opened lazily | 100 rps: p99 44.46 ms, max 169.6 ms | 12 at 100 rps, 10 in the closed loop | 22.8 / 130.1 ms | 6 pauses, 8.0 ms in total |
| GC freeze off | 800 rps: p99 109.27 ms (one 78.6 ms gen-2 pause) | 0 | 89.5 / 105.7 ms | 12 pauses, **911.7 ms** in total |

## What the benchmark found, and what changed

1. **No request latency was being recorded at all.**
   `sentinance_http_request_duration_seconds` was defined in `metrics.py` but
   nothing ever observed it.
   - A pure ASGI middleware now records every HTTP request. It labels each
     one by route template (`/api/prices/{symbol}`, never the raw path),
     records unhandled exceptions as 500 and unknown paths as `unmatched`.
   - The histogram buckets now start at 0.5 ms.
   - While building this, a test caught that the Prometheus text parser
     stopped at the `}` inside such labels.
2. **The forecast-evidence LangGraph was compiled on every request.**
   - Compiling makes LangGraph inspect each node's source code, which was
     about half of each call. The graph is now compiled once per process,
     and request data travels in the state.
   - CI measures base against head in one process. In the final run, 1,000
     calls each on a synthetic 200-row report, the median fell from
     **2.55 to 1.24 ms**, with identical output. The speedup was 1.98–2.06×
     across all five CI runs.
   - Over HTTP, before the change the endpoint saturated at about 139 rps.
     After it, the endpoint held 200 rps with p99 41.8 ms. Both figures were
     measured locally on 2 CPUs with the httpx-based first version of the
     generator.
3. **httpx was the bottleneck, not the server.** The first generator used
   httpx 0.25 with a 64-connection pool.
   - After a 0.5 s server stall, the pool needed 100 ms to over 1 s per
     request to recover. On the same server, a raw asyncio client was back
     to ~1–2 ms at once.
   - httpx also capped the closed-loop throughput of `/health/live` at
     ~760 rps, against ~8,400 rps with the raw client. Both figures are
     local, on 2 CPUs.
   - The generator now uses [`http1.py`](../apps/api/latency_bench/http1.py),
     a small HTTP/1.1 keep-alive client tested against scripted raw-socket
     servers, in the spirit of wrk.
   - Its idle-connection expiry (2 s) is below uvicorn's keep-alive timeout
     (5 s). With equal timeouts, the client reused connections the server
     was closing, and 2 requests failed with `ReadError`.
4. **The database pool filled up under load, on the event loop.** In four
   CI runs before the fix, each server process had exactly one
   `market_events` step with a 0.3–0.6 s stall: at 200 rps in three runs and
   at 400 rps in one. Once the diagnostics existed, each stalled step showed:
   - the pool opening 29–34 new connections during that step;
   - event-loop lag in the 250 ms bucket;
   - no gen-2 GC pause.

   The old pool kept 10 connections plus up to 20 overflow connections, all
   opened lazily. The first time concurrency rose, connection set-up ran in
   the middle of the burst. Overflow connections were also closed again on
   return, so churn continued: 58 more opens at 800 rps in one run.

   The fix:
   - The pool is now a fixed 20 connections (`DB_POOL_SIZE=20`,
     `DB_MAX_OVERFLOW=0`). That is at most 20 per process, where the
     previous limit was 30.
   - Startup opens all 20 connections before serving (`DB_POOL_WARM=0`
     skips this).
   - A database outage at startup is logged, and the API still starts in
     degraded mode.

   In the final run, `market_events` opened **0** connections in every step.
   The lazy-pool control, run alongside it, opened 12 at 100 rps, where its
   p99 rose to 44.5 ms.
5. **Full garbage collections scanned the whole import-time heap.**
   - Logging GC in the API process showed gen-2 collections of ~170,000
     objects taking 85–140 ms each, every few seconds under load, and freeing
     nothing (local, 2 CPUs).
   - Startup now runs `gc.collect(); gc.freeze()`, which moves ~160,000
     import-time objects out of future scans.
   - In the final run's closed-loop step, 12 gen-2 pauses cost **12.2 ms**
     in total with the freeze, and **911.7 ms** in the control without it.
     The control's p99 was 89.5 ms, against 23.4 ms with the freeze.
   - `SENTINANCE_GC_FREEZE=0` turns the freeze off.
6. **Database maintenance was ruled out.** Autovacuum's insert threshold
   schedules a full-table VACUUM shortly after a bulk load. Locally it ran
   17 s after seeding. The seed step now vacuums and checkpoints before
   anything is measured. The statistics snapshots confirm that no autovacuum
   ran during any benchmark.

`SENTINANCE_PRICE_STREAM_ENABLED=0` switches off the background exchange
poller, so outbound market calls do not mix with the measurements. It stays
on by default.

The API now exports three metrics:

| Metric | What it measures |
| --- | --- |
| `sentinance_gc_pause_seconds{generation}` | Every GC pause, recorded by a lock-free `gc` callback |
| `sentinance_event_loop_lag_seconds` | How late a 20 ms timer fires |
| `sentinance_db_connections_opened_total` | New PostgreSQL connections |

A production stall can therefore be attributed to its cause without a
benchmark.

### CI runs on this PR

| Run | Commit | Gate | Why |
| --- | --- | --- | --- |
| [51169470191](https://github.com/HuLaxx/Sentinance/actions/runs/51169470191) | `b5487b1` | failed | `market_events`@200 p99 551 ms; no diagnostics yet |
| [51171506018](https://github.com/HuLaxx/Sentinance/actions/runs/51171506018) | `5cc27c4` | failed | p99 285 ms; vacuum and checkpoint statistics ruled out autovacuum |
| [51175512174](https://github.com/HuLaxx/Sentinance/actions/runs/51175512174) | `0ad21b1` | passed | The stall moved to 400 rps (p99 400 ms, 29 new DB connections, no gen-2 pause) |
| [51177917302](https://github.com/HuLaxx/Sentinance/actions/runs/51177917302) | `1b376ed` | failed | p99 630 ms at 200 rps with 30 new connections; a fixed 30/0 control stalled once, then opened none |
| [51181563208](https://github.com/HuLaxx/Sentinance/actions/runs/51181563208) | `233043e` | **passed** | Warmed fixed pool: 0 new connections, `market_events` p99 ≤ 8.5 ms up to 800 rps |
| [51185045350](https://github.com/HuLaxx/Sentinance/actions/runs/51185045350) | `9202954` | **passed** | Reproduction on a docs-only commit, with the same code (details below) |

The reproduction run, on the same code:

| Configuration | `market_events` at 800 rps | New DB connections | Closed-loop gen-2 GC pauses | Closed-loop p99 |
| --- | --- | ---: | --- | ---: |
| This PR | p99 19.2 ms | 0 in every step | 9.5 ms in total | 24.7 ms |
| Lazy-pool control | p99 703 ms | 65 | – | – |
| GC-off control | p99 83.2 ms (3 gen-2 pauses, 150.8 ms) | – | 488 ms in total | 63.9 ms |

The gate passed again: p99 1.63, 3.65 and 3.95 ms. The evidence-workflow A/B
was 1.96× faster at the median.

## Limits

- The data is synthetic, and the load generator and the server share one
  4-CPU runner. Absolute numbers vary between runs. The gate's thresholds are
  regression guards with headroom, not production SLOs.
- There is one uvicorn worker. Prometheus metrics are per process, so
  reconciliation needs one worker, or multiprocess mode.
- HTTP/1.1 is tested without TLS, and no reverse proxy sits in front of the
  API.
- The GC and pool findings come from this workload. A different traffic mix
  needs its own measurement.

## Reproduce locally

```bash
cd apps/api
export DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/bench
alembic upgrade head
LATENCY_BENCH_SEED_ENABLED=1 PYTHONPATH=. python -m latency_bench.seed \
  --report-dir /tmp/reports --manifest /tmp/seed.json
export SENTINANCE_FORECAST_REPORT_PATH=... SENTINANCE_FORECAST_REPORT_SHA256=...  # from /tmp/seed.json
SENTINANCE_PRICE_STREAM_ENABLED=0 uvicorn main:app --port 8000 --workers 1 &
PYTHONPATH=. python -m latency_bench.run --rates 50,100,200,400 \
  --slo latency_bench/slo.json --output /tmp/bench.json --markdown /tmp/bench.md
```
