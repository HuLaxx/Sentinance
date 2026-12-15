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
