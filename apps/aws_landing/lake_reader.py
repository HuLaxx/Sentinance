"""Read the S3 landing zone back and reconcile it against what was published.

This is the consumer-side half of the at-least-once contract: duplicates
across objects are expected and removed on ``(source, symbol, event_id)``.
A missing event, an event in the wrong partition or a changed value is a
failure.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from landing import QUARANTINE_PREFIX, RAW_PREFIX


def list_keys(s3: Any, bucket: str, prefix: str) -> list[str]:
    keys: list[str] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(obj["Key"] for obj in page.get("Contents", []))
    return sorted(keys)


def decode_object(body: bytes) -> list[dict[str, Any]]:
    text = gzip.decompress(body).decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def read_prefix(s3: Any, bucket: str, prefix: str) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    for key in list_keys(s3, bucket, prefix):
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        rows.extend((key, row) for row in decode_object(body))
    return rows


def read_raw(s3: Any, bucket: str) -> list[tuple[str, dict[str, Any]]]:
    return read_prefix(s3, bucket, RAW_PREFIX + "/")


def read_quarantine(s3: Any, bucket: str) -> list[tuple[str, dict[str, Any]]]:
    return read_prefix(s3, bucket, QUARANTINE_PREFIX + "/")


def expected_partition(row: Mapping[str, Any]) -> str:
    ts = datetime.fromisoformat(str(row["observed_at"]).replace("Z", "+00:00"))
    ts = ts.astimezone(UTC)
    return f"dt={ts:%Y-%m-%d}/hour={ts:%H}/symbol={row['symbol']}"


@dataclass
class Reconciliation:
    expected: int
    landed_rows: int
    unique_landed: int
    duplicates: int
    missing: list[tuple[str, str, str]] = field(default_factory=list)
    unexpected: list[tuple[str, str, str]] = field(default_factory=list)
    mismatched: list[tuple[str, str, str]] = field(default_factory=list)
    misplaced: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (
            self.missing or self.unexpected or self.mismatched or self.misplaced
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "expected": self.expected,
            "landed_rows": self.landed_rows,
            "unique_landed": self.unique_landed,
            "duplicates": self.duplicates,
            "missing": len(self.missing),
            "unexpected": len(self.unexpected),
            "mismatched": len(self.mismatched),
            "misplaced": len(self.misplaced),
            "ok": self.ok,
        }


def _identity(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return (str(row["source"]), str(row["symbol"]), str(row["event_id"]))


def reconcile(
    expected_events: Iterable[Mapping[str, Any]],
    landed: Iterable[tuple[str, Mapping[str, Any]]],
) -> Reconciliation:
    """Compare published envelopes (contract shape) with landed rows."""
    expected: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for e in expected_events:
        expected[(e["source"], e["symbol"], e["event_id"])] = e
    landed_list = list(landed)
    seen: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    result = Reconciliation(
        expected=len(expected),
        landed_rows=len(landed_list),
        unique_landed=0,
        duplicates=0,
    )
    for key, row in landed_list:
        ident = _identity(row)
        if f"/{expected_partition(row)}/" not in f"/{key}":
            result.misplaced.append(key)
        if ident in seen:
            result.duplicates += 1
            continue
        seen[ident] = row
        source = expected.get(ident)
        if source is None:
            result.unexpected.append(ident)
            continue
        observed = datetime.fromisoformat(source["timestamp"]).astimezone(UTC)
        landed_ts = datetime.fromisoformat(
            str(row["observed_at"]).replace("Z", "+00:00")
        )
        if (
            Decimal(str(source["data"]["price"])) != Decimal(str(row["price"]))
            or Decimal(str(source["data"].get("volume", "0")))
            != Decimal(str(row["volume"]))
            or observed != landed_ts
        ):
            result.mismatched.append(ident)
    result.unique_landed = len(seen)
    result.missing = sorted(set(expected) - set(seen))
    return result
