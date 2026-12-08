# P1: Spark Structured Streaming OHLCV bars from Kafka

**Status:** implemented and CI-verified against a real Kafka broker using
**synthetic** events ([PR #45](https://github.com/HuLaxx/Sentinance/pull/45),
[run 47740140019](https://github.com/HuLaxx/Sentinance/actions/runs/47740140019)).
It is not deployed, it is not connected to a live exchange, and it is not
started by `main.py` or the Kubernetes manifests.

## What it does

```
sentinance.prices.v1 (Kafka, JSON schema_version=1, keyed source:symbol)
  -> Spark Kafka source (offsets in checkpoint, failOnDataLoss=true)
  -> envelope validation  --rejects-->  Parquet quarantine (reason, topic/partition/offset, raw value)
  -> withWatermark(observed_at, 2 minutes)
  -> dropDuplicates(source, symbol, event_id, observed_at)   [watermark-bounded state]
  -> 1-minute tumbling event-time windows per symbol
       open/close (min_by/max_by on (observed_at, source, event_id)), high, low,
       volume, VWAP, tick count, first/last event time
  -> Parquet file sink, append mode, partitioned by bar_date  [_spark_metadata commit log]
```

Code: [`apps/spark/price_stream_ohlcv.py`](../apps/spark/price_stream_ohlcv.py).
Reference model: [`apps/spark/ohlcv_reference.py`](../apps/spark/ohlcv_reference.py).
CI: [`.github/workflows/p1-spark-streaming.yml`](../.github/workflows/p1-spark-streaming.yml).

## Streaming semantics

| Concern | Behaviour | How it is tested |
| --- | --- | --- |
| Event time | Bars use the source timestamp in the envelope, not the Kafka or arrival time. | Shuffled arrival order must give the same bars as the reference model. |
| Watermark | max(event time) − 2 min. A window is appended once the watermark passes its end. | Windows appear only after a later tick moves the watermark (`test_watermark_late_data_dedup_and_quarantine`). |
| Late data | Ticks at or behind the watermark are dropped and counted in Spark's `numRowsDroppedByWatermark`. Out-of-order ticks inside the 2-minute allowance are kept. | A tick at 10:01:05 with price 999999 that arrives after the watermark reaches 10:04 must not appear in any bar. A tick at 10:04:30 must be counted. |
| Duplicates | Republished events (same source, symbol, event ID and timestamp at a new offset) count once while they are within the watermark. Duplicates older than the watermark are late and dropped. | Duplicates in the same batch, and a duplicate re-sent after a restart, must not double-count. |
| Exactly-once output | Kafka offsets and the dedup/aggregation state (RocksDB state store) are checkpointed, and the file sink commits through `_spark_metadata`. | `test_restart_resumes_from_checkpoint_without_duplicates`: stop, publish, restart. The restarted query reads only the new offsets and emits no duplicate bars. |
| Poison records | Records that fail the contract go to a quarantine query with a reason. They are not silently dropped. | Four poison records must land with four distinct reasons. |
| Contract parity | The stream accepts a strict subset of `price_event_contract.validate_price_v1`, with the same values. | `test_contract_parity.py` (30 parametrised cases). The stream also rejects exponent-notation decimals and envelopes without `volume`. |

## Measured results (CI, synthetic)

Run [47740140019](https://github.com/HuLaxx/Sentinance/actions/runs/47740140019)
on commit `39ef766`, GitHub-hosted `ubuntu-latest` (4 vCPU), Spark 3.5.3
`local[*]`, Java 17, Kafka 3.9.1 single broker, 3 partitions, 4 shuffle
partitions, RocksDB state store, `maxOffsetsPerTrigger=20000`, with the bar
and quarantine queries running together.

- **Tests:** 42 passed, 0 failed, 0 skipped (8 reference, 32 parity/static,
  2 real-broker streaming).
- **Benchmark:** 100,010 synthetic events (100,000 plus 10 watermark-flush ticks),
  keyed `source:symbol` as in production.

| Metric | Value |
| --- | --- |
| Bars emitted / expected by the reference model | 170 / 170, **reconciled exactly** |
| Rows dropped by watermark | 0 |
| Steady-state throughput (excluding the first micro-batch) | 5,484 events/s |
| Throughput including query start-up | 3,600 events/s |
| Micro-batch latency p50 / p95 / max (20k-event batches) | 3,244 / 8,852 / 10,294 ms |

These numbers are noisy on shared runners. The first CI run (the unkeyed
variant described below) measured 9,293 events/s in steady state. The unkeyed
diagnostic in run 47740140019 measured 5,733 events/s. Read the figures as
an order of magnitude, not a capacity claim.
A repeat keyed run, [47740775495](https://github.com/HuLaxx/Sentinance/actions/runs/47740775495) on commit `82850cf`, reproduced 42/42 tests and
170/170 reconciled bars with 0 drops, at 8,689 events/s steady state and
micro-batch p50/p95 of 1.8/6.3 s. The
batch latency is the time to process a 20,000-event micro-batch, not the
end-to-end latency of a single event. This is single-machine `local[*]` Spark,
not a cluster.

### Finding: partition event-time skew vs the global watermark

The first benchmark run published **unkeyed** events. librdkafka's sticky
partitioner then put long contiguous time ranges on one partition at a time.
With `maxOffsetsPerTrigger`, Spark reads every partition proportionally, so
one partition's events ran minutes ahead of another's. The single global
watermark followed the fastest partition, and the slower partitions' rows
became "late". That run dropped enough data to emit only 120 of 170 bars, and
it failed reconciliation.

Keying by `source:symbol`, which is what `apps/api/kafka_producer.py` already
does, interleaves time on every partition and fixes the problem. The workflow
keeps the unkeyed run as a labelled diagnostic: in run 47740140019 it dropped
**15,734 rows** by watermark and did not reconcile. The benchmark now fails on
any watermark drop.

## Run it locally

```bash
pip install -r apps/spark/requirements-streaming.txt   # needs Java 17
docker run -d -p 9092:9092 apache/kafka:3.9.1
cd apps/spark
SPARK_KAFKA_INTEGRATION=1 python -m pytest -v
python benchmark_streaming.py --events 100000 --report-dir ./bench
python price_stream_ohlcv.py --output /tmp/bars --quarantine /tmp/rejects \
  --checkpoint /tmp/ckpt --available-now   # catch-up run over the topic
```

## Limits and open items

- Spark 3.5 has no side output for late rows. Late rows are **counted**, not
  stored. Replaying them needs the durable Postgres ledger or the Parquet lake.
- If an event ID is republished with **different** content, the first copy seen
  wins. The Postgres ledger is the component that detects and fails on that
  conflict.
- There is no cluster deployment, Kafka authentication, schema registry or
  alerting on `numRowsDroppedByWatermark`, and no S3 sink yet. The S3 sink is
  backlog item 3, via LocalStack.
- The global watermark makes partition skew a real risk, as the diagnostic
  above shows. Producers must keep keying by source and symbol, or the
  watermark policy needs revisiting.
