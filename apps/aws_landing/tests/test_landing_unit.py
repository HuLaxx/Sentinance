"""Pure unit tests for the landing logic (no AWS, no network)."""

from __future__ import annotations

import base64
import gzip
import json
from datetime import UTC, datetime

import pytest
from lake_reader import decode_object, reconcile
from landing import (
    QUARANTINE_PREFIX,
    RAW_PREFIX,
    lambda_event_from_records,
    plan_batch,
    process_batch,
    records_from_get_records,
    records_from_lambda_event,
)
from synthetic import as_kinesis_records, make_events, poison_payloads

to_records = as_kinesis_records


class Sink:
    def __init__(self, fail_if=lambda key: False):
        self.objects: dict[str, bytes] = {}
        self.metadata: dict[str, dict] = {}
        self.fail_if = fail_if

    def __call__(self, key, body, metadata):
        if self.fail_if(key):
            raise ConnectionError(f"simulated S3 failure for {key}")
        self.objects[key] = body
        self.metadata[key] = dict(metadata)

    def raw_rows(self):
        return [
            (k, row)
            for k, body in sorted(self.objects.items())
            if k.startswith(RAW_PREFIX)
            for row in decode_object(body)
        ]


def test_lambda_event_round_trip_matches_get_records_shape():
    records = to_records(make_events(3))
    event = lambda_event_from_records(records)
    assert records_from_lambda_event(event) == records
    get_records = {
        "Records": [
            {
                "SequenceNumber": r.sequence_number,
                "PartitionKey": r.partition_key,
                "Data": r.data,
                "ApproximateArrivalTimestamp": r.arrived_at,
            }
            for r in records
        ]
    }
    assert records_from_get_records(get_records, "shardId-000000000000") == records


def test_lambda_event_decodes_base64_and_shard_from_event_id():
    payload = json.dumps(make_events(1)[0]).encode()
    event = {
        "Records": [
            {
                "eventID": "shardId-000000000003:4960000000001",
                "kinesis": {
                    "data": base64.b64encode(payload).decode(),
                    "sequenceNumber": "4960000000001",
                    "partitionKey": "synthetic:BTCUSDT",
                    "approximateArrivalTimestamp": 1764633600.5,
                },
            }
        ]
    }
    (rec,) = records_from_lambda_event(event)
    assert rec.shard_id == "shardId-000000000003"
    assert rec.data == payload
    assert rec.arrived_at == datetime(2025, 12, 2, 0, 0, 0, 500000, tzinfo=UTC)


def test_event_time_partitioning_crosses_hour_and_day_boundaries():
    # 22:30 UTC start + 4 * 2000 * 1s spacing spans 22h, 23h and the next day.
    events = make_events(8000, spacing_ms=1000)
    sink = Sink()
    result = process_batch(to_records(events), sink)
    assert result.batch_item_failures == []
    partitions = {
        k.split("/part-")[0].removeprefix(RAW_PREFIX + "/") for k in sink.objects
    }
    assert "dt=2026-12-01/hour=22/symbol=BTCUSDT" in partitions
    assert "dt=2026-12-01/hour=23/symbol=ETHUSDT" in partitions
    assert "dt=2026-12-02/hour=00/symbol=SOLUSDT" in partitions
    rec = reconcile(events, sink.raw_rows())
    assert rec.ok, rec.as_dict()
    assert rec.unique_landed == 8000 and rec.duplicates == 0


def test_partition_uses_utc_event_time_not_offset_or_arrival():
    event = make_events(1)[0]
    event["timestamp"] = "2026-12-02T01:15:00+02:00"  # 23:15 UTC on Dec 1
    sink = Sink()
    process_batch(to_records([event]), sink)
    (key,) = sink.objects
    assert "/dt=2026-12-01/hour=23/symbol=BTCUSDT/" in key
    (row,) = decode_object(sink.objects[key])
    assert row["observed_at"] == "2026-12-01T23:15:00Z"


def test_objects_are_content_addressed_and_byte_deterministic():
    events = make_events(400)
    first, second = Sink(), Sink()
    process_batch(to_records(events), first)
    # Same events, different order and sequence numbers: same keys and the
    # same event content. Only the Kinesis lineage columns differ.
    process_batch(to_records(list(reversed(events)), start_seq=9000), second)
    assert set(first.objects) == set(second.objects)
    lineage = {"kinesis_sequence_number"}
    for key in first.objects:
        a = [
            {k: v for k, v in r.items() if k not in lineage}
            for r in decode_object(first.objects[key])
        ]
        b = [
            {k: v for k, v in r.items() if k not in lineage}
            for r in decode_object(second.objects[key])
        ]
        assert a == b
    # An identical replay produces byte-identical objects (gzip mtime=0).
    third = Sink()
    process_batch(to_records(events), third)
    assert third.objects == first.objects


def test_replaying_a_batch_is_idempotent():
    records = to_records(make_events(250))
    sink = Sink()
    process_batch(records, sink)
    before = dict(sink.objects)
    process_batch(records, sink)
    assert sink.objects == before


def test_duplicates_within_a_batch_land_once():
    events = make_events(50)
    sink = Sink()
    result = process_batch(to_records(events + events[:10]), sink)
    assert result.duplicates_in_batch == 10
    rec = reconcile(events, sink.raw_rows())
    assert rec.ok and rec.landed_rows == 50 and rec.duplicates == 0


def test_poison_records_are_quarantined_with_reasons_and_do_not_block():
    events = make_events(20)
    poison = poison_payloads()
    sink = Sink()
    result = process_batch(to_records(events + poison), sink)
    assert result.quarantined == len(poison) and result.valid == 20
    assert result.batch_item_failures == []
    (qkey,) = [k for k in sink.objects if k.startswith(QUARANTINE_PREFIX)]
    assert qkey.startswith(f"{QUARANTINE_PREFIX}/dt=2026-12-02/")
    rows = decode_object(sink.objects[qkey])
    reasons = [r["reason"] for r in rows]
    assert reasons[0].startswith("undecodable")
    assert reasons[1].startswith("undecodable")
    assert any("Naive" in r for r in reasons)
    assert any("price" in r for r in reasons)
    assert any("schema_version" in r for r in reasons)
    # The original bytes are preserved for replay after a contract fix.
    assert base64.b64decode(rows[0]["payload_b64"]) == poison[0]
    assert reconcile(events, sink.raw_rows()).ok


def test_failed_write_reports_lowest_unlanded_sequence_per_shard():
    events = make_events(40)
    records = to_records(events, start_seq=5000)
    sink = Sink(fail_if=lambda key: "symbol=ETHUSDT" in key)
    result = process_batch(records, sink)
    eth_seqs = [
        int(r.sequence_number)
        for r, e in zip(records, events)
        if e["symbol"] == "ETHUSDT"
    ]
    assert result.objects_failed and all("ETHUSDT" in k for k in result.objects_failed)
    assert result.batch_item_failures == [{"itemIdentifier": str(min(eth_seqs))}]
    # Lambda replays the shard from that record: everything then lands.
    retry = [r for r in records if int(r.sequence_number) >= min(eth_seqs)]
    sink.fail_if = lambda key: False
    assert process_batch(retry, sink).batch_item_failures == []
    rec = reconcile(events, sink.raw_rows())
    assert rec.ok, rec.as_dict()


def test_failure_reporting_is_per_shard():
    a = to_records(
        make_events(8, run_id="a"), shard="shardId-000000000000", start_seq=100
    )
    b = to_records(
        make_events(8, run_id="b"), shard="shardId-000000000001", start_seq=50
    )
    result = process_batch(a + b, Sink(fail_if=lambda key: True))
    assert result.batch_item_failures == [
        {"itemIdentifier": "100"},
        {"itemIdentifier": "50"},
    ]


def test_object_body_is_gzip_ndjson_with_lineage_fields():
    sink = Sink()
    process_batch(to_records(make_events(4)), sink)
    key = next(iter(sink.objects))
    assert sink.objects[key][:2] == b"\x1f\x8b"
    lines = gzip.decompress(sink.objects[key]).decode().splitlines()
    row = json.loads(lines[0])
    assert {"kinesis_shard_id", "kinesis_sequence_number", "raw_json"} <= set(row)
    assert sink.metadata[key]["record-count"] == str(len(lines))


def test_reconcile_detects_missing_mismatched_and_misplaced_rows():
    events = make_events(6)
    sink = Sink()
    process_batch(to_records(events[:5]), sink)
    rows = sink.raw_rows()
    key0, row0 = rows[0]
    tampered = dict(row0, price="1.00")
    wrong_key = key0.replace("hour=22", "hour=03")
    rec = reconcile(events, [(key0, tampered)] + rows[1:] + [(wrong_key, row0)])
    assert len(rec.missing) == 1
    assert rec.mismatched == [(row0["source"], row0["symbol"], row0["event_id"])]
    assert rec.misplaced == [wrong_key]
    assert rec.duplicates == 1
    assert not rec.ok


def test_plan_counts_match_records():
    events = make_events(30)
    plan = plan_batch(to_records(events + poison_payloads()))
    raw = [o for o in plan.objects if o.kind == "raw"]
    assert sum(o.record_count for o in raw) == 30
    assert sum(len(o.sequence_numbers) for o in plan.objects) == 30 + len(
        poison_payloads()
    )


@pytest.mark.parametrize("bad", [b"", b"null", b"[]", b'"price_update"'])
def test_non_object_payloads_are_quarantined(bad):
    plan = plan_batch(to_records([bad]))
    assert plan.quarantined == 1 and plan.valid == 0
