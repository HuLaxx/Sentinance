import json
import math

import numpy as np
import pytest

from dataset import (
    DATASET_PATH,
    DATASET_SHA256,
    HOUR_MS,
    build_supervised,
    candles_from_rows,
    describe,
    load_candles,
)


def _rows(n=10, start=1_700_000_000_000):
    return [
        {
            "timestamp": start + i * HOUR_MS,
            "open": 100.0 + i,
            "high": 102.0 + i,
            "low": 99.0 + i,
            "close": 101.0 + i,
            "volume": 5.0 + i,
        }
        for i in range(n)
    ]


def test_pinned_sample_loads_and_is_contiguous():
    candles = load_candles()
    assert len(candles) == 1000
    assert np.all(np.diff(candles.timestamps_ms) == HOUR_MS)
    info = describe(candles)
    assert info["sha256"] == DATASET_SHA256
    assert info["first_open_utc"] == "2025-12-01T09:00:00+00:00"
    assert info["last_open_utc"] == "2026-01-12T00:00:00+00:00"


def test_hash_mismatch_is_rejected(tmp_path):
    rows = json.loads(DATASET_PATH.read_text())
    rows[500]["close"] = rows[500]["close"] * 1.0001
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_candles(tampered, DATASET_SHA256)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r.pop(4), "contiguous"),
        (lambda r: r.insert(3, dict(r[3])), "contiguous"),
        (lambda r: r[2].update(close=-1.0, low=-2.0), "positive"),
        (lambda r: r[2].update(high=50.0), "bound"),
        (lambda r: r[2].update(volume=-1.0), "Volume"),
        (lambda r: r[2].update(close=float("nan")), "Non-finite"),
        (lambda r: r[2].pop("close"), "Malformed"),
    ],
)
def test_bad_candles_are_rejected(mutate, message):
    rows = _rows()
    mutate(rows)
    with pytest.raises(ValueError, match=message):
        candles_from_rows(rows)


def test_supervised_windows_only_contain_the_past():
    candles = candles_from_rows(_rows(12))
    data = build_supervised(candles, window=3)
    close = candles.close
    for s, j in enumerate(data.origins):
        # Last feature row describes candle j + 1 (known at the origin).
        assert data.X[s, -1, 0] == pytest.approx(math.log(close[j + 1] / close[j]))
        # Target is the next return, close[j + 1] -> close[j + 2].
        assert data.y[s] == pytest.approx(math.log(close[j + 2] / close[j + 1]))
    assert data.X.shape == (len(data), 3, 3)
    assert len(data) == 12 - 1 - 3


def test_window_must_fit():
    candles = candles_from_rows(_rows(4))
    with pytest.raises(ValueError):
        build_supervised(candles, window=3)
    with pytest.raises(ValueError):
        build_supervised(candles, window=0)
