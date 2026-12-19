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
