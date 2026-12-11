"""Land Kinesis price events in S3 as a partitioned, content-addressed raw zone.

The module is pure Python with no AWS SDK import. It is shared by the Lambda
handler (``handler.py``), the in-process LocalStack tests and the benchmark.

Layout written to the landing bucket::

    raw/prices/v1/dt=YYYY-MM-DD/hour=HH/symbol=SYM/part-<sha256>.ndjson.gz
    quarantine/prices/v1/dt=YYYY-MM-DD/part-<sha256>.ndjson.gz

Guarantees, and the limits of each guarantee:

* **Contract-checked.** Each record goes through the same
  ``validate_price_v1`` contract as the Kafka/Postgres path. A record that fails
  is quarantined with its reason and never blocks the shard.
* **Event-time partitions.** Each row is partitioned by the hour of its own
  ``observed_at`` timestamp in UTC, not by its arrival time.
* **Content-addressed objects.** An object key is a SHA-256 hash of the sorted
  event identities it contains, and the gzip body is byte-deterministic
  (``mtime=0``). Replaying the same batch therefore overwrites the same keys
  with the same bytes, and the replay is idempotent.
* **Duplicates are possible across different batches.** A retry that changes
  the batch composition, such as a Lambda bisect or a partial-batch retry,
  can land the same event in two objects. Readers de-duplicate on
  ``(source, symbol, event_id)``; see ``lake_reader.reconcile``.
* **Partial-batch retries.** If an S3 write fails, the handler reports the
  lowest Kinesis sequence number it did not land as a ``batchItemFailures``
  item. Lambda then retries the shard from that record, so data is not
  silently skipped.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from price_event_contract import validate_price_v1

RAW_PREFIX = "raw/prices/v1"
QUARANTINE_PREFIX = "quarantine/prices/v1"
LANDING_FORMAT_VERSION = "1"


@dataclass(frozen=True)
class KinesisRecord:
    """One Kinesis record, from either a Lambda event or GetRecords."""

    shard_id: str
    sequence_number: str
    partition_key: str
    data: bytes
    arrived_at: datetime | None = None


def _arrival(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    return datetime.fromtimestamp(float(value), tz=UTC)


def records_from_lambda_event(event: Mapping[str, Any]) -> list[KinesisRecord]:
    """Decode the ``Records`` of a Kinesis event source mapping invocation."""
    out: list[KinesisRecord] = []
    for item in event.get("Records", []):
        kinesis = item["kinesis"]
        event_id = str(item.get("eventID", ""))
        shard_id = event_id.split(":", 1)[0] if ":" in event_id else "unknown"
        out.append(
            KinesisRecord(
                shard_id=shard_id,
                sequence_number=str(kinesis["sequenceNumber"]),
                partition_key=str(kinesis.get("partitionKey", "")),
                data=base64.b64decode(kinesis["data"]),
                arrived_at=_arrival(kinesis.get("approximateArrivalTimestamp")),
            )
        )
    return out


def records_from_get_records(
    response: Mapping[str, Any], shard_id: str
) -> list[KinesisRecord]:
    """Convert a boto3 ``get_records`` response (``Data`` is already bytes)."""
    return [
        KinesisRecord(
            shard_id=shard_id,
            sequence_number=str(r["SequenceNumber"]),
            partition_key=str(r.get("PartitionKey", "")),
            data=bytes(r["Data"]),
            arrived_at=_arrival(r.get("ApproximateArrivalTimestamp")),
        )
        for r in response.get("Records", [])
    ]


def lambda_event_from_records(
    records: Sequence[KinesisRecord], *, stream_arn: str = "arn:aws:kinesis:local"
) -> dict[str, Any]:
    """Build the event shape Lambda's Kinesis event source mapping delivers."""
    return {
        "Records": [
            {
                "kinesis": {
                    "kinesisSchemaVersion": "1.0",
                    "partitionKey": r.partition_key,
                    "sequenceNumber": r.sequence_number,
                    "data": base64.b64encode(r.data).decode("ascii"),
                    "approximateArrivalTimestamp": (
                        r.arrived_at.timestamp() if r.arrived_at else None
                    ),
                },
                "eventSource": "aws:kinesis",
                "eventVersion": "1.0",
                "eventID": f"{r.shard_id}:{r.sequence_number}",
                "eventName": "aws:kinesis:record",
                "eventSourceARN": stream_arn,
                "awsRegion": "eu-west-2",
            }
            for r in records
        ]
    }


def _iso_z(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class LandedRow:
    source: str
    symbol: str
    event_id: str
    observed_at: datetime
    price: str
    volume: str
    shard_id: str
    sequence_number: str
    raw_json: str

    @property
    def identity(self) -> tuple[str, str, str]:
        return (self.source, self.symbol, self.event_id)

    @property
    def partition(self) -> str:
        ts = self.observed_at.astimezone(UTC)
        return f"dt={ts:%Y-%m-%d}/hour={ts:%H}/symbol={self.symbol}"

    def to_json(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "symbol": self.symbol,
            "event_id": self.event_id,
            "observed_at": _iso_z(self.observed_at),
            "price": self.price,
            "volume": self.volume,
            "kinesis_shard_id": self.shard_id,
            "kinesis_sequence_number": self.sequence_number,
            "landing_format_version": LANDING_FORMAT_VERSION,
            "raw_json": self.raw_json,
        }


@dataclass(frozen=True)
class QuarantinedRow:
    reason: str
    shard_id: str
    sequence_number: str
    partition_key: str
    payload_b64: str
    arrived_at: datetime | None

    def to_json(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "kinesis_shard_id": self.shard_id,
            "kinesis_sequence_number": self.sequence_number,
            "partition_key": self.partition_key,
            "payload_b64": self.payload_b64,
            "arrived_at": _iso_z(self.arrived_at) if self.arrived_at else None,
        }


def classify(
    record: KinesisRecord,
) -> LandedRow | QuarantinedRow:
    """Validate one record against the price contract, or quarantine it."""
    try:
        raw = json.loads(record.data.decode("utf-8"))
        event = validate_price_v1(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _quarantine(record, f"undecodable: {type(exc).__name__}")
    except (TypeError, ValueError) as exc:
        return _quarantine(record, f"contract: {exc}")
    return LandedRow(
        source=event.source,
        symbol=event.symbol,
        event_id=event.source_event_id,
        observed_at=event.observed_at,
        price=str(event.price),
        volume=str(event.volume),
        shard_id=record.shard_id,
        sequence_number=record.sequence_number,
        raw_json=json.dumps(raw, sort_keys=True, separators=(",", ":")),
    )


def _quarantine(record: KinesisRecord, reason: str) -> QuarantinedRow:
    return QuarantinedRow(
        reason=reason[:300],
        shard_id=record.shard_id,
        sequence_number=record.sequence_number,
        partition_key=record.partition_key,
        payload_b64=base64.b64encode(record.data[:262_144]).decode("ascii"),
        arrived_at=record.arrived_at,
    )


def _ndjson_gzip(rows: Iterable[Mapping[str, Any]]) -> bytes:
    text = "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows
    )
    # mtime=0 makes the compressed bytes depend on the content only.
    return gzip.compress(text.encode("utf-8"), compresslevel=6, mtime=0)


def _digest(parts: Iterable[str]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:32]


@dataclass(frozen=True)
class PlannedObject:
    key: str
    body: bytes
    kind: str  # "raw" or "quarantine"
    record_count: int
    sequence_numbers: tuple[str, ...]

    @property
    def metadata(self) -> dict[str, str]:
        return {
            "record-count": str(self.record_count),
            "landing-format-version": LANDING_FORMAT_VERSION,
            "kind": self.kind,
        }


@dataclass
class BatchPlan:
    objects: list[PlannedObject]
    valid: int
    quarantined: int
    duplicates_in_batch: int


def plan_batch(records: Sequence[KinesisRecord]) -> BatchPlan:
    """Group a batch into deterministic raw and quarantine objects."""
    by_partition: dict[str, dict[tuple[str, str, str], LandedRow]] = defaultdict(dict)
    # Every sequence number in the batch is owned by the object that lands
    # it. Duplicates belong to the object that holds the kept copy.
    owners: dict[str, list[str]] = defaultdict(list)
    quarantined: list[QuarantinedRow] = []
    valid = duplicates = 0
    for record in records:
        row = classify(record)
        if isinstance(row, QuarantinedRow):
            quarantined.append(row)
            continue
        valid += 1
        bucket = by_partition[row.partition]
        if row.identity in bucket:
            duplicates += 1
            owners[f"{row.partition}|{'|'.join(row.identity)}"].append(
                row.sequence_number
            )
            continue
        bucket[row.identity] = row
        owners[f"{row.partition}|{'|'.join(row.identity)}"].append(row.sequence_number)

    objects: list[PlannedObject] = []
    for partition in sorted(by_partition):
        rows = sorted(
            by_partition[partition].values(),
            key=lambda r: (r.observed_at, r.source, r.event_id),
        )
        digest = _digest(
            f"{r.source}|{r.symbol}|{r.event_id}|{_iso_z(r.observed_at)}"
            for r in sorted(rows, key=lambda r: r.identity)
        )
        seqs: list[str] = []
        for r in rows:
            seqs.extend(owners[f"{partition}|{'|'.join(r.identity)}"])
        objects.append(
            PlannedObject(
                key=f"{RAW_PREFIX}/{partition}/part-{digest}.ndjson.gz",
                body=_ndjson_gzip(r.to_json() for r in rows),
                kind="raw",
                record_count=len(rows),
                sequence_numbers=tuple(seqs),
            )
        )

    by_day: dict[str, list[QuarantinedRow]] = defaultdict(list)
    for q in quarantined:
        day = f"{q.arrived_at:%Y-%m-%d}" if q.arrived_at else "unknown"
        by_day[day].append(q)
    for day in sorted(by_day):
        rows_q = sorted(by_day[day], key=lambda q: (q.shard_id, int(q.sequence_number)))
        digest = _digest(f"{q.shard_id}|{q.sequence_number}" for q in rows_q)
        objects.append(
            PlannedObject(
                key=f"{QUARANTINE_PREFIX}/dt={day}/part-{digest}.ndjson.gz",
                body=_ndjson_gzip(q.to_json() for q in rows_q),
                kind="quarantine",
                record_count=len(rows_q),
                sequence_numbers=tuple(q.sequence_number for q in rows_q),
            )
        )
    return BatchPlan(
        objects=objects,
        valid=valid,
        quarantined=len(quarantined),
        duplicates_in_batch=duplicates,
    )


PutObject = Callable[[str, bytes, Mapping[str, str]], None]


@dataclass
class BatchResult:
    records: int
    valid: int
    quarantined: int
    duplicates_in_batch: int
    objects_written: list[str] = field(default_factory=list)
    objects_failed: list[str] = field(default_factory=list)
    batch_item_failures: list[dict[str, str]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "records": self.records,
            "valid": self.valid,
            "quarantined": self.quarantined,
            "duplicates_in_batch": self.duplicates_in_batch,
            "objects_written": len(self.objects_written),
            "objects_failed": len(self.objects_failed),
            "retry_from_sequence": (
                self.batch_item_failures[0]["itemIdentifier"]
                if self.batch_item_failures
                else None
            ),
        }


def process_batch(
    records: Sequence[KinesisRecord], put_object: PutObject
) -> BatchResult:
    """Write every planned object and report the earliest record not landed.

    Kinesis checkpoints are per shard. The failure reported is the lowest
    sequence number among the failed objects in each shard, so Lambda
    replays that shard from there.
    """
    plan = plan_batch(records)
    result = BatchResult(
        records=len(records),
        valid=plan.valid,
        quarantined=plan.quarantined,
        duplicates_in_batch=plan.duplicates_in_batch,
    )
    shard_of = {r.sequence_number: r.shard_id for r in records}
    failed_by_shard: dict[str, int] = {}
    for obj in plan.objects:
        try:
            put_object(obj.key, obj.body, obj.metadata)
        except Exception:  # noqa: BLE001 - any write failure must be retried
            result.objects_failed.append(obj.key)
            for seq in obj.sequence_numbers:
                shard = shard_of.get(seq, "unknown")
                current = failed_by_shard.get(shard)
                if current is None or int(seq) < current:
                    failed_by_shard[shard] = int(seq)
            continue
        result.objects_written.append(obj.key)
    result.batch_item_failures = [
        {"itemIdentifier": str(seq)} for _, seq in sorted(failed_by_shard.items())
    ]
    return result
