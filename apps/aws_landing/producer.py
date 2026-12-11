"""Publish contract-valid price envelopes to a Kinesis data stream.

Records are keyed ``source:symbol``, the same key the Kafka producer uses, so
each instrument stays ordered within one shard. ``PutRecords`` can partially
fail, for example on ``ProvisionedThroughputExceededException``. Only the
failed entries are retried, with exponential backoff, and the call raises if
any entry is still failing after ``max_attempts``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MAX_RECORDS_PER_CALL = 500  # Kinesis PutRecords limit
MAX_BYTES_PER_CALL = 5 * 1024 * 1024
MAX_RECORD_BYTES = 1024 * 1024


@dataclass
class PutStats:
    records: int = 0
    calls: int = 0
    retried_entries: int = 0
    bytes_sent: int = 0


def encode_event(event: Mapping[str, Any]) -> dict[str, Any]:
    data = json.dumps(event, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_RECORD_BYTES:
        raise ValueError("Kinesis records are limited to 1 MiB")
    key = f"{event.get('source', 'unknown')}:{event.get('symbol', 'unknown')}"
    return {"Data": data, "PartitionKey": key}


def chunk_entries(entries: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split entries into calls that respect the 500-record and 5 MiB limits."""
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for entry in entries:
        entry_size = len(entry["Data"]) + len(entry["PartitionKey"].encode("utf-8"))
        if current and (
            len(current) >= MAX_RECORDS_PER_CALL
            or size + entry_size > MAX_BYTES_PER_CALL
        ):
            chunks.append(current)
            current, size = [], 0
        current.append(entry)
        size += entry_size
    if current:
        chunks.append(current)
    return chunks


def put_entries(
    kinesis: Any,
    stream_name: str,
    entries: Sequence[dict[str, Any]],
    *,
    max_attempts: int = 8,
    base_delay: float = 0.05,
    sleep: Callable[[float], None] = time.sleep,
) -> PutStats:
    stats = PutStats(records=len(entries))
    for chunk in chunk_entries(entries):
        pending = list(chunk)
        stats.bytes_sent += sum(len(e["Data"]) for e in chunk)
        for attempt in range(max_attempts):
            stats.calls += 1
            response = kinesis.put_records(StreamName=stream_name, Records=pending)
            if not response.get("FailedRecordCount"):
                pending = []
                break
            pending = [
                entry
                for entry, outcome in zip(pending, response["Records"], strict=True)
                if outcome.get("ErrorCode")
            ]
            stats.retried_entries += len(pending)
            sleep(min(base_delay * (2**attempt), 2.0))
        if pending:
            raise RuntimeError(
                f"{len(pending)} Kinesis entries still failing after {max_attempts} attempts"
            )
    return stats


def put_price_events(
    kinesis: Any, stream_name: str, events: Iterable[Mapping[str, Any]], **kwargs: Any
) -> PutStats:
    return put_entries(
        kinesis, stream_name, [encode_event(e) for e in events], **kwargs
    )
