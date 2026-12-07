"""Spark Structured Streaming: Kafka price events -> event-time OHLCV bars.

Reads the versioned ``sentinance.prices.v1`` Kafka topic (the same envelope the
durable Postgres ledger consumes, see ``apps/api/price_event_contract.py``) and
writes one-minute OHLCV bars to Parquet.

Streaming guarantees, and where they come from:

* **Event time, not arrival time.** Bars are keyed by the source timestamp in
  the envelope. Out-of-order ticks inside the allowed lateness land in the
  right bar.
* **Watermark and late data.** ``withWatermark(observed_at, delay)`` bounds
  state. A window is finalised and appended once the watermark passes its end;
  ticks older than the watermark are dropped by Spark and counted in
  ``numRowsDroppedByWatermark`` (exported in the query progress and by
  ``late_rows_dropped``).
* **Idempotent re-publication.** Producer retries that republish the same
  source event at a new Kafka offset are removed with a watermark-bounded
  ``dropDuplicates`` on ``(source, symbol, event_id, observed_at)``.
* **Exactly-once output.** The Kafka source offsets and aggregation state are
  checkpointed, and the Parquet file sink commits through its
  ``_spark_metadata`` log, so a restarted query neither loses nor duplicates
  bars (Spark's documented end-to-end exactly-once for replayable source +
  idempotent file sink).
* **Poison records are quarantined, not lost.** Records that fail the
  envelope contract are written, with a reason, to a separate Parquet
  quarantine by a second query over the same topic.

The validator is deliberately a strict subset of
``price_event_contract.validate_price_v1``: anything the stream accepts, the
Python contract also accepts with the same values (checked by
``tests/test_contract_parity.py``). The stream additionally rejects decimals
in exponent notation and envelopes without an explicit ``volume``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.streaming import StreamingQuery

PRICE_V1_TOPIC = "sentinance.prices.v1"
SPARK_VERSION = "3.5.3"
KAFKA_PACKAGE = f"org.apache.spark:spark-sql-kafka-0-10_2.12:{SPARK_VERSION}"
ROCKSDB_PROVIDER = (
    "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider"
)

PRICE_DECIMAL = T.DecimalType(30, 12)  # matches NUMERIC(30,12) in Postgres
VOLUME_SUM_DECIMAL = T.DecimalType(38, 12)

# Plain decimal notation within NUMERIC(30,12): at most 18 integer digits and
# 12 fractional digits.
CANONICAL_DECIMAL = r"^[0-9]{1,18}(\.[0-9]{1,12})?$"
VALID_SYMBOL = r"^[A-Z0-9]{2,20}$"
VALID_SOURCE = r"^[a-z][a-z0-9_-]{1,31}$"
# ISO-8601 with a mandatory UTC offset; naive timestamps fail to parse.
ISO_WITH_OFFSET = "yyyy-MM-dd'T'HH:mm:ss[.SSSSSS]XXX"

ENVELOPE_SCHEMA = T.StructType(
    [
        T.StructField("type", T.StringType()),
        T.StructField("schema_version", T.LongType()),
        T.StructField("source", T.StringType()),
        T.StructField("event_id", T.StringType()),
        T.StructField("symbol", T.StringType()),
        T.StructField("timestamp", T.StringType()),
        T.StructField(
            "data",
            T.StructType(
                [
                    T.StructField("price", T.StringType()),
                    T.StructField("volume", T.StringType()),
                ]
            ),
        ),
    ]
)


@dataclass(frozen=True)
class StreamConfig:
    bootstrap_servers: str
    output_path: str
    checkpoint_path: str
    quarantine_path: str
    topic: str = PRICE_V1_TOPIC
    window: str = "1 minute"
    watermark: str = "2 minutes"
    starting_offsets: str = "earliest"
    max_offsets_per_trigger: int | None = None
    processing_time: str | None = "1 second"
    available_now: bool = False
    query_name: str = "sentinance_ohlcv_1m"


def build_spark_session(
    app_name: str = "SentinanceStreamingOHLCV",
    *,
    master: str = "local[*]",
    shuffle_partitions: int = 4,
    rocksdb_state: bool = True,
) -> SparkSession:
    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.jars.packages", KAFKA_PACKAGE)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.legacy.timeParserPolicy", "CORRECTED")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.streaming.noDataMicroBatches.enabled", "true")
        .config("spark.ui.enabled", "false")
    )
    if rocksdb_state:
        builder = builder.config(
            "spark.sql.streaming.stateStore.providerClass", ROCKSDB_PROVIDER
        )
    return builder.getOrCreate()


def read_price_topic(spark: SparkSession, cfg: StreamConfig) -> DataFrame:
    reader = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", cfg.bootstrap_servers)
        .option("subscribe", cfg.topic)
        .option("startingOffsets", cfg.starting_offsets)
        # Never silently skip offsets that aged out of retention.
        .option("failOnDataLoss", "true")
    )
    if cfg.max_offsets_per_trigger:
        reader = reader.option("maxOffsetsPerTrigger", str(cfg.max_offsets_per_trigger))
    return reader.load()


def _reject_reason(
    env: Column, observed_at: Column, price: Column, volume: Column
) -> Column:
    price_raw = env["data"]["price"]
    volume_raw = env["data"]["volume"]
    event_id = env["event_id"]
    # \p{Z} and \s cover the unicode whitespace Python's str.strip() removes.
    id_without_space = F.regexp_replace(event_id, r"[\s\p{Z}]", "")
    return (
        F.when(env.isNull() | env["type"].isNull(), F.lit("not_a_price_update_object"))
        .when(env["type"] != "price_update", F.lit("not_a_price_update_object"))
        .when(
            env["schema_version"].isNull() | (env["schema_version"] != 1),
            F.lit("unsupported_schema_version"),
        )
        .when(
            env["symbol"].isNull() | ~env["symbol"].rlike(VALID_SYMBOL),
            F.lit("invalid_symbol"),
        )
        .when(
            env["source"].isNull() | ~env["source"].rlike(VALID_SOURCE),
            F.lit("invalid_source"),
        )
        .when(
            event_id.isNull()
            | (F.length(id_without_space) == 0)
            | (F.length(event_id) > 128),
            F.lit("invalid_event_id"),
        )
        .when(observed_at.isNull(), F.lit("invalid_or_naive_timestamp"))
        .when(
            price_raw.isNull() | ~price_raw.rlike(CANONICAL_DECIMAL),
            F.lit("non_canonical_price"),
        )
        .when(price.isNull() | (price <= 0), F.lit("non_positive_price"))
        .when(
            volume_raw.isNull() | ~volume_raw.rlike(CANONICAL_DECIMAL),
            F.lit("non_canonical_volume"),
        )
        .when(volume.isNull() | (volume < 0), F.lit("negative_volume"))
    )


def parse_price_events(kafka_df: DataFrame) -> DataFrame:
    """Decode Kafka records into typed ticks plus a ``reject_reason`` column.

    Works on both streaming and static DataFrames with a binary/string
    ``value`` column, which is how the contract-parity test runs it without a
    broker.
    """
    raw_value = F.col("value").cast("string")
    env = F.from_json(raw_value, ENVELOPE_SCHEMA)
    with_env = kafka_df.withColumn("raw_value", raw_value).withColumn("_env", env)
    e = F.col("_env")
    observed_at = F.to_timestamp(e["timestamp"], ISO_WITH_OFFSET)
    price = e["data"]["price"].cast(PRICE_DECIMAL)
    volume = e["data"]["volume"].cast(PRICE_DECIMAL)
    meta = [
        c
        for c in ("topic", "partition", "offset", "timestamp")
        if c in kafka_df.columns
    ]
    return with_env.select(
        *[
            F.col(c).alias("kafka_timestamp") if c == "timestamp" else F.col(c)
            for c in meta
        ],
        e["source"].alias("source"),
        e["event_id"].alias("event_id"),
        e["symbol"].alias("symbol"),
        observed_at.alias("observed_at"),
        price.alias("price"),
        volume.alias("volume"),
        _reject_reason(e, observed_at, price, volume).alias("reject_reason"),
        F.col("raw_value"),
    )


def build_ohlcv_bars(events: DataFrame, *, window: str, watermark: str) -> DataFrame:
    """Watermarked, de-duplicated, event-time tumbling-window OHLCV bars."""
    accepted = events.where(F.col("reject_reason").isNull()).select(
        "source", "event_id", "symbol", "observed_at", "price", "volume"
    )
    deduped = accepted.withWatermark("observed_at", watermark).dropDuplicates(
        ["source", "symbol", "event_id", "observed_at"]
    )
    order = F.struct("observed_at", "source", "event_id")
    price_d = F.col("price").cast("double")
    volume_d = F.col("volume").cast("double")
    bars = deduped.groupBy(F.window("observed_at", window).alias("w"), "symbol").agg(
        F.min_by("price", order).alias("open"),
        F.max("price").alias("high"),
        F.min("price").alias("low"),
        F.max_by("price", order).alias("close"),
        F.sum("volume").cast(VOLUME_SUM_DECIMAL).alias("volume"),
        F.count(F.lit(1)).alias("tick_count"),
        F.sum(price_d * volume_d).alias("_notional"),
        F.sum(volume_d).alias("_volume_d"),
        F.min("observed_at").alias("first_event_at"),
        F.max("observed_at").alias("last_event_at"),
    )
    return bars.select(
        "symbol",
        F.col("w.start").alias("window_start"),
        F.col("w.end").alias("window_end"),
        "open",
        "high",
        "low",
        "close",
        "volume",
        F.when(F.col("_volume_d") > 0, F.col("_notional") / F.col("_volume_d")).alias(
            "vwap"
        ),
        "tick_count",
        "first_event_at",
        "last_event_at",
        F.to_date("w.start").alias("bar_date"),
    )


def quarantined_records(events: DataFrame) -> DataFrame:
    return events.where(F.col("reject_reason").isNotNull()).select(
        "topic", "partition", "offset", "kafka_timestamp", "reject_reason", "raw_value"
    )


def _with_trigger(writer, cfg: StreamConfig):
    if cfg.available_now:
        return writer.trigger(availableNow=True)
    if cfg.processing_time:
        return writer.trigger(processingTime=cfg.processing_time)
    return writer


def start_pipeline(
    spark: SparkSession, cfg: StreamConfig
) -> tuple[StreamingQuery, StreamingQuery]:
    """Start the bar query and the quarantine query; returns both handles."""
    events = parse_price_events(read_price_topic(spark, cfg))
    bars = build_ohlcv_bars(events, window=cfg.window, watermark=cfg.watermark)
    bar_writer = (
        bars.writeStream.queryName(cfg.query_name)
        .format("parquet")
        .outputMode("append")
        .option("path", cfg.output_path)
        .option("checkpointLocation", f"{cfg.checkpoint_path}/bars")
        .partitionBy("bar_date")
    )
    quarantine_writer = (
        quarantined_records(events)
        .writeStream.queryName(f"{cfg.query_name}_quarantine")
        .format("parquet")
        .outputMode("append")
        .option("path", cfg.quarantine_path)
        .option("checkpointLocation", f"{cfg.checkpoint_path}/quarantine")
    )
    return (
        _with_trigger(bar_writer, cfg).start(),
        _with_trigger(quarantine_writer, cfg).start(),
    )


def late_rows_dropped(query: StreamingQuery) -> int:
    """Rows dropped by the watermark across the query's retained progress."""
    total = 0
    for progress in query.recentProgress:
        for op in progress.get("stateOperators", []) or []:
            total += int(op.get("numRowsDroppedByWatermark", 0) or 0)
    return total


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bootstrap-servers", default="127.0.0.1:9092")
    p.add_argument("--topic", default=PRICE_V1_TOPIC)
    p.add_argument("--output", required=True, help="Parquet directory for bars")
    p.add_argument("--quarantine", required=True, help="Parquet directory for rejects")
    p.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    p.add_argument("--window", default="1 minute")
    p.add_argument("--watermark", default="2 minutes")
    p.add_argument("--max-offsets-per-trigger", type=int, default=None)
    p.add_argument(
        "--available-now",
        action="store_true",
        help="Process everything currently in the topic, then stop (catch-up mode).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = StreamConfig(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        output_path=args.output,
        quarantine_path=args.quarantine,
        checkpoint_path=args.checkpoint,
        window=args.window,
        watermark=args.watermark,
        max_offsets_per_trigger=args.max_offsets_per_trigger,
        available_now=args.available_now,
    )
    spark = build_spark_session()
    bars_q, quarantine_q = start_pipeline(spark, cfg)
    spark.streams.awaitAnyTermination()
    for q in (bars_q, quarantine_q):
        if q.exception():
            raise RuntimeError(str(q.exception()))


if __name__ == "__main__":
    main()
