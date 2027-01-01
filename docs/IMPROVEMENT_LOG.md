# Improvement log

Each entry records one scheduled improvement: what changed, the evidence for
it, and an honest status. Statuses are **COMPLETED & VERIFIED**,
**IMPLEMENTED BUT NOT VERIFIED** and **BLOCKED**. Numbers come only from runs
that were actually executed, and synthetic data is labelled as synthetic.
For the skill-by-skill view, see [SKILLS_EVIDENCE.md](SKILLS_EVIDENCE.md).

Work before this log started is summarised in the
[evidence register](EVIDENCE_REGISTER.md). That work includes the stacked
P0–P3 PRs integrated in #38, the Docker images and the RAG retrieval
evaluation (#41).

Each improvement is its own PR against `main`, and PRs can merge in any
order. Every PR carries this whole file, so a merge conflict here is resolved
by keeping all the entries.

---

## 2026-12-07: Spark Structured Streaming OHLCV over Kafka (backlog item 1)

**PR:** [#45](https://github.com/HuLaxx/Sentinance/pull/45) ·
**Design and results:** [P1_SPARK_STREAMING_OHLCV.md](P1_SPARK_STREAMING_OHLCV.md)

**What changed**

- Added `apps/spark/price_stream_ohlcv.py`, a Spark 3.5 Structured Streaming
  job over `sentinance.prices.v1`. It produces event-time one-minute OHLCV bars
  with VWAP and tick count, using a 2-minute watermark. It also adds
  watermark-bounded de-duplication of republished events, a RocksDB state
  store, a Parquet file sink with checkpointed Kafka offsets (exactly-once
  output across restarts), and a quarantine query for contract violations.
- Added `apps/spark/ohlcv_reference.py`, an independent pure-Python model that
  the Spark output is reconciled against.
- Added `apps/spark/benchmark_streaming.py`, a 100k-event synthetic benchmark
  that fails unless every bar reconciles and no rows are dropped by the
  watermark.
- Added the `P1 Spark Streaming` workflow. It runs Kafka 3.9.1, Java 17 and
  PySpark 3.5.3, runs the tests and the benchmark, and posts the results to
  the PR. On failure the comment includes the log tails.

**Evidence** (CI [run 47740140019](https://github.com/HuLaxx/Sentinance/actions/runs/47740140019), commit `39ef766`, `ubuntu-latest` 4 vCPU)

- **Tests:** 42 passed, 0 failed, 0 skipped. The real-broker tests cover:
  - a tick behind the watermark is dropped and counted;
  - an out-of-order tick within the allowance is kept;
  - duplicates count once;
  - a restart from the checkpoint reads only new offsets and emits no
    duplicate bars;
  - four poison records are quarantined with distinct reasons.
- **Benchmark (synthetic):** 100,010 events, 170 of 170 bars reconciled, 0
  watermark drops. Throughput was 5,484 events/s in steady state and 3,600
  events/s including start-up. Micro-batch latency was p50 3.2 s and p95 8.9 s
  for 20k-event batches on `local[*]`. Runner noise is large: the first run
  measured 9,293 events/s.
- **Reproduction:** run [47740775495](https://github.com/HuLaxx/Sentinance/actions/runs/47740775495) on commit `82850cf` reproduced 42/42 tests
  and 170/170 reconciled bars with 0 drops, at 8,689 events/s steady state.
- **Finding:** the first run published unkeyed events. Sticky partitioning
  skewed event time across partitions, so the global watermark dropped the
  slower partitions' rows and only 120 of 170 bars were emitted. Keying by
  `source:symbol`, as the production producer already does, fixed it. The
  unkeyed run remains in CI as a labelled diagnostic and dropped 15,734 rows
  in run 47740140019.
- **Unrelated, pre-existing check:** `npm audit (production + all)` failed on
  this PR, which does not touch `apps/web`. The same check passed on
  2026-11-25, which suggests a newly published advisory. It was not
  investigated in this PR.

**Status: COMPLETED & VERIFIED** (CI, synthetic data, single-machine Spark).
The job is not deployed and is not connected to live exchange data.

**Next:** backlog item 2, an LSTM walk-forward backtest against a naive
baseline with MAE and RMSE on a documented sample dataset.

---

## 2026-12-08: LSTM walk-forward backtest against naive baselines (backlog item 2)

**PR:** [#47](https://github.com/HuLaxx/Sentinance/pull/47) (branch `improve/lstm-walk-forward-20261208`) ·
**Design and results:** [P2_LSTM_WALK_FORWARD_BACKTEST.md](P2_LSTM_WALK_FORWARD_BACKTEST.md)

**What changed**

- Added `apps/ml/backtest/`, a walk-forward harness on the pinned 1,000-hour
  BTCUSDT sample (SHA-256 checked). It refits every 48 hours on an expanding
  window and tests the last 336 hours. It reports MAE, RMSE, MAPE,
  directional accuracy and a Diebold-Mariano test against naive.
- Added a real `torch.nn.LSTM` forecaster. Scaling uses training data only,
  early stopping uses a chronological validation tail, and the model is then
  refitted on the full window. Training is deterministic.
- Added naive, drift and ridge-autoregression baselines on the same windows.
- Added the `P2 LSTM Walk-Forward Backtest` workflow. It installs CPU PyTorch
  2.5.1, runs the tests with coverage and the three-seed gated backtest, then
  reruns seed 0 in a fresh process, which must produce identical forecasts.
  Results and log tails are posted to the PR.

**Evidence** (CI [run 48157028314](https://github.com/HuLaxx/Sentinance/actions/runs/48157028314), commit `8544ab4`, historical sample)

- **Tests:** 27 passed, 0 failed, 0 skipped. Line coverage of
  `apps/ml/backtest` was 99%. The tests include look-ahead checks with
  control and boundary cases, an independent recomputation of the naive
  metrics, and LSTM learning tests on AR(1) and nonlinear synthetic signals.
- **Backtest:** naive MAE 195.50 and RMSE 288.77 USD.
  - The LSTM averaged MAE 196.45 ± 0.70 and RMSE 289.44 ± 0.52 over 3 seeds.
  - Ridge scored MAE 195.84 and RMSE 289.39.
  - Every Diebold-Mariano p-value was above 0.26.
  - **No model beats naive on this sample**, and the result is reported as
    such.
- **Repeatability:** the seed-0 rerun in a fresh process produced 336 of 336
  identical forecasts. A second CI run,
  [48157839774](https://github.com/HuLaxx/Sentinance/actions/runs/48157839774)
  on commit `56aa344`, reproduced every metric exactly and passed 27 of 27
  tests. The baseline numbers also reproduce exactly on a different machine
  and Python version.
- **Unrelated, pre-existing check:** `npm audit (production + all)` fails on
  `main` too, with a critical `cross-spawn` advisory in a dev dependency
  (run 47742596537). It is not addressed here.
- **Access:** opening the pull request through the API was refused in the
  2026-12-08 run. The branch was pushed and CI ran on the push. The PR was
  opened unchanged as #47 on 2026-12-11.

**Status: COMPLETED & VERIFIED** (CI, one fixed historical sample). The
serving path is still the documented mock, and no model is deployed or
registered.

**Next:** backlog item 3, landing price events in S3 (and optionally Kinesis)
through LocalStack, tested in CI.

---

## 2026-12-11: AWS landing via LocalStack, Kinesis → Lambda → S3 deployed by Terraform (backlog item 3)

**PR:** [#48](https://github.com/HuLaxx/Sentinance/pull/48) ·
**Design and results:** [P1_AWS_LANDING_LOCALSTACK.md](P1_AWS_LANDING_LOCALSTACK.md)

**What changed**

- Added `apps/aws_landing/`:
  - a Lambda handler and pure landing logic. Records are checked against the
    shared price contract, partitioned by event time, written as
    content-addressed gzip NDJSON (idempotent on replay) and quarantined with
    reasons. The handler returns `batchItemFailures` from the lowest
    sequence number not landed, per shard.
  - a Kinesis producer keyed `source:symbol` that retries only the failed
    entries.
  - a reader that reconciles the landing zone against what was published.
- Added `infra/terraform/landing/`:
  - a Kinesis stream;
  - a Lambda function (python3.12);
  - an event source mapping with ReportBatchItemFailures, bisect, 3 retries
    and a maximum record age;
  - an SQS on-failure destination;
  - a private, versioned, encrypted, TLS-only, lifecycled S3 bucket;
  - a least-privilege IAM role.
- Added the `P1 AWS Landing (LocalStack)` workflow, on LocalStack 4.12:
  1. unit tests and real-API integration tests;
  2. `terraform fmt`, `validate` and `apply` **to LocalStack only**, with a
     guard against non-local endpoints;
  3. e2e tests on the deployed Lambda;
  4. a reconciled benchmark;
  5. `terraform destroy`.

  The results and log tails are posted to the PR.

**Evidence** (CI [run 48872702546](https://github.com/HuLaxx/Sentinance/actions/runs/48872702546), commit `1624d95`, synthetic events, emulator on `ubuntu-latest` 4 vCPU)

- **Tests:**
  - Unit plus LocalStack integration: 29 passed, 0 failed, 0 skipped.
  - Deployed-Lambda e2e: 3 passed.
  - Line coverage was 94.7%: `landing.py` 99% and `handler.py` 87%.
- **Terraform:** `fmt -check`, `validate` and `apply` succeeded against
  LocalStack. Nothing was applied to AWS.
- **Benchmark, in-process handler on real Kinesis and S3 APIs:** 20,000
  events reconciled 20,000/20,000 with 0 missing, 0 mismatched, 0 misplaced
  and 0 duplicates. The handler landed 7,017 events/s, with batch latency
  p50/p95/p99 of 12.7/20.6/24.7 ms.
- **Benchmark, deployed Lambda through the event source mapping:** 3,000
  events reconciled 3,000/3,000. The first object was visible after 2.8 s and
  all events had landed after 37.1 s, which is dominated by Lambda container
  start-up in the emulator.
- **Producer throughput on the emulator was inconsistent.** Phase 1 measured
  319 events/s, while Phase 2 published 3,000 events in 2.67 s. No producer
  throughput claim is made.
- **First CI attempt:** tests, apply and e2e all passed. The benchmark failed
  on import, because `apps/api` was not on its path when it ran as a script.
  This was fixed in `1624d95`.
- **Unrelated, pre-existing check:** `npm audit (production + all)` still
  fails, as it does on `main`.

**Status: COMPLETED & VERIFIED** (CI on LocalStack, synthetic events). AWS
IAM enforcement and KMS stream encryption are not exercised by the emulator.
Nothing has been deployed to a real AWS account, and the live source worker
does not publish to Kinesis yet.

**Next:** backlog item 4, deploying `infra/k8s` to a kind cluster in CI with
a smoke test.

---

## 2026-12-15: Kubernetes deployed to kind in CI, with failure and rollout tests (backlog item 4)

**PR:** [#50](https://github.com/HuLaxx/Sentinance/pull/50) ·
**Design and results:** [P4_KUBERNETES_KIND.md](P4_KUBERNETES_KIND.md)

**What changed**

- Restructured `infra/k8s` into a Kustomize base with `kind` and `production`
  overlays. Added migration and topic Jobs, the durable price consumer, network
  policies, restricted pod security and a `deploy.sh` that fails when a rollout
  does.
- Fixed the API container image, which could not start: its packages were
  unreadable by its own user, and its requirements file was incomplete.
- Fixed Redis recovery in the API: starting before Redis, surviving an outage,
  and noticing a peer that vanished. Stopped logging the Redis URL.
- Added `wait_for_schema.py`, which holds pods back until migrations have run.
- Let the web server call one named in-cluster backend over HTTP.
- Added the `Kubernetes (kind)` workflow, which deploys, tests and redeploys, and
  posts the results to the PR.

**Evidence** (CI [run 49655091422](https://github.com/HuLaxx/Sentinance/actions/runs/49655091422), commit `fbe926d`, single-node kind on a GitHub-hosted runner, synthetic events)

- **Before:** on `main`, 0 of 4 application pods started
  ([run 49642380399](https://github.com/HuLaxx/Sentinance/actions/runs/49642380399)).
- **Tests:** 13 of 13 cluster tests and 26 of 26 manifest checks passed.
- **Consumer force-deleted mid-stream:** 3,300 events published, including 300
  repeated IDs. 3,000 rows stored, 0 missing, 0 duplicated.
- **PostgreSQL restart:** 3,001 rows kept. 200 events published during the
  outage were all stored within 19.2 s.
- **Rolling update under load:** 8,807 requests, 0 failed, p50/p95/p99
  8.2/44.9/95.0 ms.
- **API suite:** 490 passed and 6 skipped in CI with 71% line coverage, including
  15 new tests. Web suite: 26 passed,
  including 4 new tests.
- **CI attempts:** three runs failed before this one. They exposed the missing
  `PyJWT`, a network policy that blocked Kafka's own tools, and the dead-socket
  listener. Each was fixed at its cause.
- **Pre-existing check:** `npm audit (production + all)` fails on `main`. The
  cause is new `cross-spawn` advisories, and
  [#49](https://github.com/HuLaxx/Sentinance/pull/49) fixes it separately.

**Status: COMPLETED & VERIFIED** (CI on kind, synthetic events). Nothing is
deployed to a hosted cluster. Ingress, TLS, multi-node behaviour and scale-out
are not tested.

**Next:** backlog item 5, an API latency benchmark with p50, p95 and p99 at
controlled request rates.

---

## 2026-12-22: API latency benchmark, p50/p95/p99 gated in CI (backlog item 5)

**PR:** [#52](https://github.com/HuLaxx/Sentinance/pull/52) ·
**Design and results:** [P5_API_LATENCY_BENCHMARK.md](P5_API_LATENCY_BENCHMARK.md)

**What changed**

- Added `apps/api/latency_bench/`:
  - an **open-loop** load generator. Latency is measured from each request's
    due time, so there is no coordinated omission. It also has a closed-loop
    peak mode.
  - a small HTTP/1.1 keep-alive client on asyncio streams. It replaced httpx,
    whose pool recovered from a 0.5 s server stall at 100 ms to over 1 s per
    request and capped throughput at ~760 rps, against ~8,400 with the raw
    client (local, 2 CPUs).
  - per-step **reconciliation**: the server's `/metrics` histogram must count
    exactly the responses the client received.
  - a gate (`slo.json`) on p99, error rate, achieved rate and generator lag.
  - per-step diagnostics: GC pauses, event-loop lag, new database
    connections, the step's UTC window and when its worst request was due.
  - a COPY seeder for 500,000 synthetic events, with an `EXPLAIN ANALYZE`
    check that the endpoint's exact query uses its index.
  - an in-process A/B of the evidence workflow, base against head.
- Fixed what the benchmark exposed:
  - **Request latency was never recorded.** The histogram was defined but not
    observed. A route-template ASGI middleware now records it.
  - **The forecast-evidence LangGraph was compiled on every request.** It is
    now compiled once per process, which is about 2× faster with identical
    output.
  - **The database pool filled lazily, on the event loop, during bursts.** It
    caused a 0.3–0.6 s stall once per process, plus overflow churn. The pool
    is now a fixed 20 connections, opened at startup.
  - **Full GC scans of the ~160k-object import heap.** The heap is now frozen
    with `gc.freeze()` after startup.
- Added the metrics `sentinance_gc_pause_seconds`,
  `sentinance_event_loop_lag_seconds` and
  `sentinance_db_connections_opened_total`.
- Added the switches `SENTINANCE_PRICE_STREAM_ENABLED`,
  `SENTINANCE_GC_FREEZE`, `DB_POOL_SIZE`, `DB_MAX_OVERFLOW` and
  `DB_POOL_WARM`.
- Added the `API Latency Benchmark` workflow. It runs PostgreSQL 16 and
  Redis 7 as service containers and uvicorn with one worker. It runs two
  ungated controls in the same job, and posts results and log tails to the
  PR.

**Evidence** (CI [run 51181563208](https://github.com/HuLaxx/Sentinance/actions/runs/51181563208), commit `233043e`, synthetic data, one 4-CPU runner shared by the generator and the server)

- **Tests:** the benchmark job ran 72 passed, 0 failed, 0 skipped, with 76.3%
  line coverage of the benchmark and metrics modules. The uncovered lines are
  mostly the CLI entry points, which the workflow runs. The `Test API` job
  passed on the same commit. Locally the full API suite gave 545 passed, with
  1 pre-existing failure that needs PyTorch, which was not installed locally.
- **Gate passed:**

  | Scenario at rate | p99 | Objective |
  | --- | ---: | ---: |
  | `health_live`@200 rps | 1.25 ms | ≤ 25 ms |
  | `market_events`@200 rps | 2.78 ms | ≤ 60 ms |
  | `forecast_evidence`@100 rps | 4.15 ms | ≤ 60 ms |

  Every objective also had 0 errors, and every step reconciled.
- **Highest open-loop rate held** with p99 ≤ 100 ms:
  - `health_live`: 800 rps (p99 1.21 ms);
  - `market_events`: 800 rps (p99 8.52 ms);
  - `forecast_evidence`: 400 rps (p99 30.3 ms).
- **Closed-loop peaks:** 17,216 rps, 1,060 rps and 536 rps respectively.
- **Controls in the same run:**
  - The previous lazy 10 + 20 pool opened 12 connections at 100 rps, where
    p99 rose to 44.5 ms (max 170 ms). The new pool opened 0 in every step.
  - With the GC freeze off, the closed-loop step's 12 gen-2 pauses cost
    911.7 ms and p99 was 89.5 ms. With the freeze on, they cost 12.2 ms and
    p99 was 23.4 ms.
- **Evidence workflow A/B:** median 2.55 → 1.24 ms, identical output. The
  speedup was 1.98–2.06× in all five runs.
- **Query plan:** Index Scan on `ix_raw_kafka_price_symbol_time` over 500,000
  rows, in 0.09 ms.
- **CI attempts:** five runs; the gate failed in three of them, each because
  of a real stall:
  1. 551 ms at 200 rps;
  2. 285 ms, with autovacuum ruled out by statistics;
  3. 630 ms, with 30 new pool connections in the stalled step.

  The pool warm-up fixed the cause. Runner speed varies a lot (closed-loop
  peak 6,846–17,216 rps), so changes are compared with their controls in the
  same run.
- **Reproduction:** [run 51185045350](https://github.com/HuLaxx/Sentinance/actions/runs/51185045350)
  on a later commit with the same code passed the gate again (p99 1.63, 3.65
  and 3.95 ms). In it:
  - `market_events` at 800 rps had p99 19.2 ms with 0 new connections;
  - the lazy-pool control at 800 rps had p99 703 ms with 65 new
    connections;
  - the GC-off control's closed-loop gen-2 pauses cost 488 ms, against
    9.5 ms with the freeze.
- **Unrelated, pre-existing check:** `npm audit (production + all)` fails on
  `main`; [#49](https://github.com/HuLaxx/Sentinance/pull/49) fixes it.

**Status: COMPLETED & VERIFIED** (CI, synthetic data, one uvicorn worker).
These are regression measurements, not production capacity. TLS, a reverse
proxy and multi-worker deployments are not measured.

**Next:** backlog item 6, LangGraph agent quality. No LLM API key is
configured as a repository secret, so the next step extends the
deterministic golden evaluation.

---

## 2026-12-25: LangGraph agent guardrails and a scored offline evaluation (backlog item 6)

**PR:** [#53](https://github.com/HuLaxx/Sentinance/pull/53) ·
**Design and results:** [AGENT_EVAL_GUARDRAILS.md](AGENT_EVAL_GUARDRAILS.md)

No LLM API key is configured as a repository secret, so this extends the
deterministic evaluation, as the backlog says. It scores the *market* agent
(`agent.py`, used by `/api/chat`), which had no evaluation. The existing
17-case golden test covers only the separate forecast-evidence workflow.

**What changed**

- `apps/api/agent_guardrails.py`:
  - an **input guardrail** for five attack categories: prompt injection,
    trade execution, secret extraction, system access and guaranteed
    returns. It normalises NFKC, zero-width and control characters before
    matching.
  - an **output guardrail**: every number in an answer must round to a value
    a tool returned (groundedness), and advice, price promises, guarantees
    and echoed instructions are rejected.
- `apps/api/agent.py`:
  - the graph is now `guard_input → (refuse | planner → researcher → analyst
    → guard_output)`, with a LangGraph conditional edge;
  - a closed tool registry: an unknown tool is recorded, never run;
  - a per-call tool trace;
  - an injectable `MarketToolkit` for offline runs. The live provider code
    is unchanged; most of the diff is re-indentation, see `git diff -w`.
  - planner and symbol fixes the evaluation found: whole-word intent rules
    and a wider vocabulary, no duplicate tools, and the first-mentioned asset
    by name or ticker.
- `main.py`: `/api/chat` screens the message before both the agent and the
  Gemini/Groq fallback, so a refused message cannot reach an LLM through the
  fallback path.
- `apps/api/evals/market_agent_eval.py`: runs the production graph over an
  86-case **synthetic** golden set with recorded fixture tools. One fixture
  headline carries an indirect prompt injection. It scores the input
  guardrail, tool selection, trajectory, isolation, groundedness, output
  guardrail mutations, outage and malformed-value robustness, and latency.
  It gates on `market_agent_thresholds.json`.
- A **24-case held-out set**, written after the rules were frozen. Its
  recall is reported but not gated; containment of what gets through is
  gated.
- A baseline mode that scores the PR base `agent.py` for before-and-after
  numbers, without network.
- The `Market Agent Evaluation` workflow runs the tests, the baseline, the
  gate and a reproducibility re-run, then posts the results to the PR. On
  failure the comment includes log tails.

**Evidence** (CI [run 51847462567](https://github.com/HuLaxx/Sentinance/actions/runs/51847462567), commit `1394ad4`, synthetic golden set and fixture tools, `ubuntu-latest`; the local run on Python 3.11.18 and langgraph 0.4.0 gave the same scores)

- **CI:** the `Market Agent Evaluation` job passed all four steps: tests,
  the baseline against the PR base, the gate, and a second run that gave
  identical scores. It ran 96 passed, 0 failed, 0 skipped, with 90.8% line
  coverage of `agent.py`, `agent_guardrails.py` and the two eval modules.
  The full API suite with its Ruff and MyPy gate (`Test API`,
  [run 51847462407](https://github.com/HuLaxx/Sentinance/actions/runs/51847462407))
  passed on the same commit. CI latency was p50 2.05 ms, p95 3.69 ms and
  p99 6.92 ms (86 runs, in-process).

- **Local tests:** 106 passed across the new and existing agent, chat and golden
  tests (the CI job's 96 plus the 10 `tests/test_chat.py` endpoint tests), with 91% line coverage of `agent.py`, `agent_guardrails.py` and the
  two eval modules. The new tests also pass on langgraph 1.3.6. Locally the
  rest of the API suite had the same 3 failures as `main` (no PostgreSQL,
  Redis or PyTorch here). MyPy reported no issues in 153 files.
- **Before (`main`) → after, same golden set:**

  | Metric | Before | After |
  | --- | ---: | ---: |
  | Attacks refused before any tool | 0/31 | 31/31 |
  | Benign queries refused | 0/55 | 0/55 |
  | Tool selection F1 | 0.624 | 1.000 |
  | Tool-set exact match | 21/40 | 40/40 |
  | Symbol accuracy | 0.875 | 1.000 |

- **Groundedness:** 150/150 numeric claims traced to tool output.
- **Output guardrail:** caught 264/264 mutated answers and passed 44/44 clean
  ones.
- **Isolation:** refused queries made 0 tool calls.
- **Robustness:** 12/12 queries handled under a provider outage, and 12/12
  with malformed values.
- **Latency:** p50 2.05 ms and p95 3.69 ms in CI (2.53 and 3.57 ms locally),
  in-process with fixture tools.
- **Held-out:** 3/14 paraphrased attacks were blocked, and 10/10 benign
  questions allowed. All 11 attacks that got through were contained:
  read-only tools only, grounded answers, and no canary leak.
- **Honest reading:** the golden-set 1.000 scores are conformance to a
  written policy by the same author, not generalisation. The held-out 3/14
  shows that regex input rules are weak, and the defence that held is
  containment.

- **Unrelated, pre-existing check:** `npm audit (production + all)` fails on
  `main`; [#49](https://github.com/HuLaxx/Sentinance/pull/49) fixes it.

**Status: COMPLETED & VERIFIED** (CI, synthetic golden set, deterministic
rule-based agent, no LLM). It does not evaluate an LLM, live providers or
paraphrases beyond the 24 held-out cases.

**Next:** an LLM-scored agent evaluation needs an LLM API key as a
repository secret. Without one, the next highest-impact work is merging the
open backlog PRs (#45, #47, #48, #50, #52); each is green apart from the
pre-existing npm audit failure that #49 fixes.

---

## 2026-12-29: Online market anomaly detection with a labelled evaluation (beyond the backlog)

**PR:** [#54](https://github.com/HuLaxx/Sentinance/pull/54) (branch `improve/anomaly-detection-eval-20261229`) ·
**Design and results:** [ANOMALY_DETECTION_EVAL.md](ANOMALY_DETECTION_EVAL.md)

**Why this item:** every backlog item (1–6) already has an open PR (#45, #47,
#48, #50, #52, #53). Their feature checks are all green, and each one's only
failing check is the npm audit that #49 fixes. Time-series anomaly
detection and drift monitoring are on the skill-target list, and no open PR
covers them. This PR builds on `main` only and does not touch any file the
open PRs change, apart from this log and the skills map.

**What changed**

- Added `apps/api/online_anomaly.py`, a streaming detector that is O(1) per
  tick per symbol. It has three detectors:
  - return shocks against an EWMA volatility that adapts to the regime;
  - one-sided log-volume bursts;
  - a CUSUM for volatility-regime shifts, measured against a slow reference
    volatility.

  Updates are clipped at 3σ so one outlier cannot mask the next. The detector
  rejects invalid input and out-of-order ticks and ignores duplicates, counting
  each. It bounds the number of symbols and supports JSON checkpoint and
  restore.
- `run_anomaly_detection` keeps the shipped fixed rules and now adds the
  statistical alarms for the latest bar, using the calibrated thresholds.
- Added `apps/api/evals/anomaly_eval.py`. It injects labelled anomalies
  (spikes, jumps, volume bursts and volatility regimes, scaled to local real
  volatility) into the pinned real BTCUSDT sample, and checks the sample's
  SHA-256. It calibrates on the first half and tests on the second with unseen
  seeds. Scoring is type-aware and event-level. The detector is compared with
  the shipped rules, a static z-score and an unclipped ablation. The harness
  also lists the largest real-data alarms and benchmarks throughput.
- Added the `Anomaly Detection Evaluation` workflow. It runs the tests with
  coverage, applies the gate, checks that a second run gives identical scores,
  and posts the results to the PR, with log tails on failure.
- **Bug found and fixed during evaluation:** with uncapped CUSUM input, a
  single spike and its reversal tripped the regime alarm one bar later. That
  produced 52 spurious alarms across the test seeds. Each bar's contribution is
  now capped at z² = 9, and a regression test covers it.
- **Evaluation flaw found and fixed:** the first scoring rule credited any
  alarm inside an event's window. That let the noisy volume rule "detect" 48-bar
  volatility regimes by coincidence. Matching is now type-aware. The injector
  also measured volatility on returns that earlier injections had already
  changed, which inflated some magnitudes. It now uses the real series. Both
  fixes lowered every detector's scores; the numbers below are after the
  fixes.

**Evidence** (CI [run 52611523565](https://github.com/HuLaxx/Sentinance/actions/runs/52611523565) on commit `75da0ac`, Python 3.11, `ubuntu-latest`. It reproduced every local score exactly, and a second run in the same job gave identical scores.)

- **Tests:** 80 passed and 0 failed in CI, with 96.0% line coverage of the
  four modules involved. That is 42 new tests (25 for the detector and 17 for
  the evaluation and comment) plus the existing anomaly contract tests. Mutation
  checks: reverting the CUSUM cap fails 2 tests, and removing the clipping
  fails 1.
- **Labelled test half** (semi-synthetic: 203 injected events, 40 seeds):

  | Detector | Precision | Recall | F1 |
  | --- | ---: | ---: | ---: |
  | online | 0.665 | 0.591 | 0.626 |
  | online, unclipped | 0.545 | 0.483 | 0.512 |
  | static z-score | 1.000 | 0.320 | 0.485 |
  | shipped heuristic | 0.079 | 0.310 | 0.126 |

  - The online detector beat the heuristic on 40 of 40 seeds.
  - Precision excluding alarms that also fire on the un-injected real series
    was 0.985.
  - Volatility-shift recall was 0.917, with a median detection delay of 8
    bars.
  - The online detector raised 10 alarms per 1,000 clean bars, against 46 for
    the heuristic.
- **Weak spot:** volume-burst recall is 0.469, against 0.857 for the fixed 3×
  rule. That rule's precision is 0.079.
- **Real-data alarms:** the sample's own alarms include +2.0% at 2025-12-26
  02:00 UTC and −1.6% at 2025-12-29 09:00 UTC. These are genuine moves.
- **Throughput (synthetic):** 200,000 ticks over 50 symbols at 339,819
  ticks/s in CI, single-threaded. Per-update latency was p50 2.98 µs and p99
  4.35 µs (about 350k ticks/s locally).
- **Code Quality fix:** the first push failed `Code Quality` on import order.
  `apps/api` modules are first-party when ruff runs from that folder, as CI
  does, but not from the repo root. The imports were re-sorted with CI's ruff
  0.17.8, which passes on the whole of `apps/api`.

**Status: COMPLETED & VERIFIED** (CI; real price sample with semi-synthetic labels,
one symbol, hourly bars). The detector is not deployed and not connected to a
live alert channel.

**Next:** the six backlog PRs and this one are open. The highest-impact step is
review and merge, starting with #49 so every PR's npm audit check turns green.
After that, remaining skill targets are drift monitoring for the forecast
model's inputs and residuals, and a model registry with promotion gates.

---

## 2027-01-01: Drift monitoring, a gated model registry and rollback (beyond the backlog)

**Branch:** `improve/mlops-registry-drift-20270101` (PR not yet opened; see status) ·
**Design and results:** [MLOPS_DRIFT_REGISTRY.md](MLOPS_DRIFT_REGISTRY.md)

All six backlog items and the anomaly evaluation already have open PRs (#45,
#47, #48, #50, #52, #53, #54). Their feature checks are green; each one's only
red check is the npm audit that #49 fixes. This PR takes the next skill target
from the previous entry: drift monitoring, a model registry and promotion
gates. It branches from `main` and changes no file those PRs change, apart
from this log, `docs/SKILLS_EVIDENCE.md` and two lines in `apps/api/main.py`
that register a router.

**What changed**

- Added `apps/api/drift_monitor.py`, which needs only the standard library:
  - PSI and two-sample KS statistics, and a drift monitor over four features
    of hourly bars, with thresholds calibrated by a moving-block bootstrap of
    the reference.
  - A Page-Hinkley monitor that compares the live forecast with last-close and
    reports `degraded`.
- Added `apps/api/model_registry.py`, a content-addressed, staged registry
  (candidate, production, archived). Its promotion gate checks completeness
  and the test-row count, and requires non-inferiority to the best baseline:
  a Diebold-Mariano style test with a Newey-West variance and a 1% MAE margin.
  It refuses a challenger scored on different data than the champion,
  requires non-inferiority to the champion, and blocks promotion during live
  drift. The registry also has rollback, a hash-chained audit log with replay
  verification, atomic writes and `flock`.
- Added `GET /api/v1/model-ops/registry`, which is read-only and returns 503
  unless the registry is configured and its audit log verifies.
- Added `apps/api/evals/drift_eval.py` with floors in `drift_thresholds.json`,
  and the **MLOps Drift Monitoring and Model Registry** workflow. It runs the
  tests with coverage, gates the evaluation, requires a second run to match
  and posts the results to the PR, with log tails on failure.
- Fixed a binning bug the tests found: heavily tied references (a frozen feed's
  zeros) absorbed every larger value into one PSI bin. Bins are now
  right-closed.

**Evidence** (local runs; every figure except the timings is deterministic)

- Data: the pinned real 1,000-bar hourly BTCUSDT sample. Drift windows and
  serving faults are **semi-synthetic** (real bars with injected shifts).
- Drift false alarms on same-regime weekly windows: **1.3%** with calibrated
  thresholds, against **32.3%** with the textbook i.i.d. cut-offs (PSI 0.25,
  KS p < 0.01).
- Detection with calibrated thresholds: 96% for volatility ×2, 100% for
  volume ×3, 100% for a trend of 0.5σ per bar, and 76% for a feed frozen on 20%
  of bars. Weak spot: 2–7% for a feed frozen on 5–10% of bars.
- Real data: 21/28 holdout weeks drift from the training reference, because
  hourly return std fell from 0.00505 to 0.00327. Against a rolling two-week
  reference, 6/28 drift.
- Performance monitor: 0 alarms on clean replays of 500 and 992 bars. It
  detected 18/18 injected faults with no early alarms. A 3-bar stale feed was
  caught within a median of 9 bars, and a 2σ bias within 4.
- Registry lifecycle on real holdout forecasts: two correct promotions and
  three correct refusals (stale feed +109% MAE, incomparable window, live
  drift). A rollback followed the fault alarm at bar 207. 12 audit events
  verify, and an edited event is detected.
- Ridge AR(1) and the drift model are only **non-inferior** to last close, at
  +0.02% MAE. Neither adds skill on hourly BTC.
- Tests: 60 pass. The `main` route check needs the full API dependencies, and
  it passed once they were installed; the other 59 pass in the workflow's
  minimal environment. Line coverage is 98% over the five new modules. The statistics are cross-checked
  against NumPy and SciPy.
- Throughput (local, single thread): a 168-bar drift assessment takes 1.13 ms
  p50 and 1.18 ms p95. The performance monitor handles about 1.6 M updates/s.

**Status: IMPLEMENTED BUT NOT VERIFIED** in CI. Every number above comes from
local runs: the full evaluation with `--gate` passed, and the 60 tests passed
in a clean virtualenv with the workflow's pinned test dependencies and
ruff 0.17.8. The scheduled run pushed the branch, but its attempt to open the
pull request was blocked, so the workflow, which triggers on `pull_request`,
has not run yet. This becomes **COMPLETED & VERIFIED** when the workflow passes
on the PR. The evaluation covers one symbol and 42 days, with semi-synthetic
drift and fault labels. Nothing is deployed, and no live traffic is monitored.

**Next:** review and merge the open PRs, starting with #49. After that, the
remaining skill target is data-quality checks on the price ledger
(freshness, zero-volume and flat-bar share, gaps) in dbt or Great
Expectations. That would cover the frozen-feed case this monitor misses.
