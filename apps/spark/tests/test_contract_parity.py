"""The Spark validator must never accept what the Python envelope contract rejects.

Runs the streaming transformations on static DataFrames (no broker needed):
``parse_price_events`` against ``price_event_contract.validate_price_v1`` and
``build_ohlcv_bars`` against the independent reference model.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, date
from decimal import Decimal

import pytest
from helpers import assert_bars_equal, envelope, grid_ticks, tick
from price_event_contract import validate_price_v1

from ohlcv_reference import reference_bars

pytestmark = pytest.mark.spark


def _base(**overrides) -> dict:
    record = {
        "type": "price_update",
        "schema_version": 1,
        "source": "fixture_exchange",
        "event_id": "synthetic-1",
        "symbol": "BTCUSDT",
        "timestamp": "2026-11-16T10:00:00+00:00",
        "data": {"price": "101.25", "volume": "2"},
    }
    record.update(overrides)
    return record


def _data(**overrides) -> dict:
    data = {"price": "101.25", "volume": "2"}
    data.update(overrides)
    return data


# (case id, raw Kafka value, expected stream reject_reason or None if accepted)
BOTH_ACCEPT = [
    ("canonical", _base(), None),
    ("microseconds", _base(timestamp="2026-11-16T10:00:00.123456+00:00"), None),
    ("zulu", _base(timestamp="2026-11-16T10:00:00Z"), None),
    ("non_utc_offset", _base(timestamp="2026-11-16T15:30:00+05:30"), None),
    ("zero_volume", _base(data=_data(volume="0")), None),
    (
        "max_precision",
        _base(data=_data(price="123456789012345678.123456789012")),
        None,
    ),
    ("made_by_producer", envelope(tick("ETHUSDT", 12.5, "3000.5", "0.25")), None),
]

BOTH_REJECT = [
    ("not_json", "this is not json", "not_a_price_update_object"),
    ("json_array", "[1, 2]", "not_a_price_update_object"),
    ("wrong_type", _base(type="trade"), "not_a_price_update_object"),
    ("schema_v2", _base(schema_version=2), "unsupported_schema_version"),
    ("lowercase_symbol", _base(symbol="btcusdt"), "invalid_symbol"),
    ("bad_source", _base(source="Fixture"), "invalid_source"),
    ("blank_event_id", _base(event_id="   "), "invalid_event_id"),
    ("tab_event_id", _base(event_id="\t"), "invalid_event_id"),
    ("long_event_id", _base(event_id="x" * 129), "invalid_event_id"),
    (
        "naive_timestamp",
        _base(timestamp="2026-11-16T10:00:00"),
        "invalid_or_naive_timestamp",
    ),
    ("garbage_timestamp", _base(timestamp="yesterday"), "invalid_or_naive_timestamp"),
    ("zero_price", _base(data=_data(price="0")), "non_positive_price"),
    ("negative_price", _base(data=_data(price="-1")), "non_canonical_price"),
    ("nan_price", _base(data=_data(price="NaN")), "non_canonical_price"),
    (
        "too_many_decimals",
        _base(data=_data(price="1.0000000000001")),
        "non_canonical_price",
    ),
    (
        "too_many_digits",
        _base(data=_data(price="1234567890123456789")),
        "non_canonical_price",
    ),
    ("negative_volume", _base(data=_data(volume="-1")), "non_canonical_volume"),
    ("missing_data", {k: v for k, v in _base().items() if k != "data"}, None),
    ("string_schema_version", _base(schema_version="1"), None),
    ("bool_schema_version", _base(schema_version=True), None),
]

# Documented strictness: Python accepts these, the stream quarantines them.
STREAM_STRICTER = [
    ("exponent_price", _base(data=_data(price="1E+2")), "non_canonical_price"),
    ("missing_volume", _base(data={"price": "101.25"}), "non_canonical_volume"),
    ("json_number_price", _base(data={"price": 101.25, "volume": "1"}), "any"),
]

ALL_CASES = BOTH_ACCEPT + BOTH_REJECT + STREAM_STRICTER


def _raw(value) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _python_verdict(raw: str):
    try:
        return validate_price_v1(json.loads(raw))
    except (ValueError, TypeError):
        return None


@pytest.fixture(scope="module")
def parsed(spark):
    from price_stream_ohlcv import parse_price_events

    rows = [(case_id, _raw(value)) for case_id, value, _ in ALL_CASES]
    df = spark.createDataFrame(rows, "case_id string, value string")
    out = parse_price_events(df).collect()
    by_value = {}
    for row in out:
        by_value.setdefault(row["raw_value"], row)
    return {case_id: by_value[_raw(value)] for case_id, value, _ in ALL_CASES}


@pytest.mark.parametrize(
    "case_id,value,_", BOTH_ACCEPT, ids=[c[0] for c in BOTH_ACCEPT]
)
def test_both_accept_with_identical_values(parsed, case_id, value, _):
    row = parsed[case_id]
    py = _python_verdict(_raw(value))
    assert py is not None, "fixture should be valid under the Python contract"
    assert row["reject_reason"] is None
    assert row["symbol"] == py.symbol
    assert row["source"] == py.source
    assert row["event_id"] == py.source_event_id
    assert row["observed_at"].replace(tzinfo=UTC) == py.observed_at
    assert Decimal(row["price"]) == py.price
    assert Decimal(row["volume"]) == py.volume


@pytest.mark.parametrize(
    "case_id,value,reason", BOTH_REJECT, ids=[c[0] for c in BOTH_REJECT]
)
def test_both_reject(parsed, case_id, value, reason):
    assert _python_verdict(_raw(value)) is None
    got = parsed[case_id]["reject_reason"]
    assert got is not None
    if reason is not None:
        assert got == reason


@pytest.mark.parametrize(
    "case_id,value,reason", STREAM_STRICTER, ids=[c[0] for c in STREAM_STRICTER]
)
def test_stream_is_stricter_where_documented(parsed, case_id, value, reason):
    assert _python_verdict(_raw(value)) is not None
    got = parsed[case_id]["reject_reason"]
    if reason == "any":
        # Either quarantined, or accepted with exactly the contract's values.
        if got is None:
            py = _python_verdict(_raw(value))
            assert Decimal(parsed[case_id]["price"]) == py.price
        return
    assert got == reason


def test_stream_accepts_subset_of_contract(parsed):
    for case_id, value, _ in ALL_CASES:
        if parsed[case_id]["reject_reason"] is None:
            assert _python_verdict(_raw(value)) is not None, case_id


def test_static_bars_match_reference_model(spark):
    """Same transformations, batch mode: shuffled arrivals plus duplicates."""
    from price_stream_ohlcv import build_ohlcv_bars, parse_price_events

    ticks = grid_ticks(["BTCUSDT", "ETHUSDT"], range(4), step_seconds=7)
    ticks.append(tick("BTCUSDT", 61, "100", "0"))  # zero-volume tick
    arrivals = ticks + random.Random(7).sample(ticks, 15)  # republished duplicates
    random.Random(11).shuffle(arrivals)
    df = spark.createDataFrame(
        [(json.dumps(envelope(t)),) for t in arrivals], "value string"
    )
    bars = build_ohlcv_bars(
        parse_price_events(df), window="1 minute", watermark="2 minutes"
    )
    rows = bars.collect()
    assert_bars_equal(rows, reference_bars(ticks))
    assert {r["bar_date"] for r in rows} == {date(2026, 11, 16)}
