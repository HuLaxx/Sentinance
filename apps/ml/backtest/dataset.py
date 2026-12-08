"""Pinned hourly OHLCV sample and the supervised windows built from it.

The sample is ``apps/api/data/btc_training_data.json``: 1,000 contiguous
BTCUSDT one-hour candles from 2025-12-01 09:00 UTC to 2026-01-12 00:00 UTC.
It was committed with the repository's initial commit. The values and schema
match Binance ``/api/v3/klines`` output, but the collection run was not
recorded, so it is treated as a fixed historical sample. It is not a licensed
benchmark and not evidence of live performance.

Timing convention (no look-ahead):

* ``close[i]`` is known at the end of candle ``i``.
* ``returns[i] = log(close[i + 1] / close[i])`` and feature row ``i`` describe
  candle ``i + 1``, so both are known at the end of candle ``i + 1``.
* A sample with origin ``j`` sees feature rows ``j - window + 1 .. j`` (known by
  the end of candle ``j + 1``) and its target is ``returns[j + 1]``, the return
  from ``close[j + 1]`` to ``close[j + 2]``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = REPO_ROOT / "apps" / "api" / "data" / "btc_training_data.json"
DATASET_SHA256 = "43dd4dd00c22803c367a3b646f10b198d8dbaeb22059e0b32042a0fdfa717d8c"
HOUR_MS = 3_600_000
FEATURE_NAMES = ("log_return", "log_high_low_range", "log1p_volume")


@dataclass(frozen=True)
class Candles:
    timestamps_ms: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __len__(self) -> int:
        return int(self.close.shape[0])


@dataclass(frozen=True)
class SupervisedSet:
    """Windows ``X[s]`` and targets ``y[s]`` with their forecast origins."""

    X: np.ndarray  # (samples, window, features)
    y: np.ndarray  # (samples,) next one-hour log return
    origins: np.ndarray  # (samples,) origin index j for each sample
    window: int

    def __len__(self) -> int:
        return int(self.y.shape[0])


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candles_from_rows(rows: list[dict]) -> Candles:
    """Validate rows and return arrays. Rejects gaps, disorder and bad prices."""
    if len(rows) < 3:
        raise ValueError("Need at least three candles")
    keys = ("timestamp", "open", "high", "low", "close", "volume")
    try:
        table = np.array([[float(row[k]) for k in keys] for row in rows])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Malformed candle row: {exc}") from exc
    if not np.all(np.isfinite(table)):
        raise ValueError("Non-finite candle value")
    ts = table[:, 0].astype(np.int64)
    if not np.array_equal(ts.astype(float), table[:, 0]):
        raise ValueError("Timestamps must be integer milliseconds")
    if np.any(np.diff(ts) != HOUR_MS):
        raise ValueError("Candles must be contiguous, ordered one-hour bars")
    o, h, low, c, v = (table[:, k] for k in range(1, 6))
    if np.any(np.minimum.reduce([o, h, low, c]) <= 0):
        raise ValueError("Prices must be positive")
    if np.any(h < np.maximum(o, c)) or np.any(low > np.minimum(o, c)):
        raise ValueError("High/low do not bound open/close")
    if np.any(v < 0):
        raise ValueError("Volume must be non-negative")
    return Candles(ts, o, h, low, c, v)


def load_candles(
    path: Path = DATASET_PATH, expected_sha256: str | None = DATASET_SHA256
) -> Candles:
    """Load the pinned sample. A hash mismatch is an error, not a warning."""
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise ValueError(
                f"Dataset hash mismatch for {path}: {actual} != {expected_sha256}"
            )
    return candles_from_rows(json.loads(Path(path).read_text()))


def feature_matrix(candles: Candles) -> tuple[np.ndarray, np.ndarray]:
    """Return (features[m, 3], returns[m]) with m = len(candles) - 1."""
    returns = np.log(candles.close[1:] / candles.close[:-1])
    hl_range = np.log(candles.high[1:] / candles.low[1:])
    volume = np.log1p(candles.volume[1:])
    return np.stack([returns, hl_range, volume], axis=1), returns


def build_supervised(candles: Candles, window: int) -> SupervisedSet:
    if window < 1:
        raise ValueError("window must be >= 1")
    features, returns = feature_matrix(candles)
    m = returns.shape[0]
    origins = np.arange(window - 1, m - 1)
    if origins.size == 0:
        raise ValueError("Not enough candles for this window")
    X = np.stack([features[j - window + 1 : j + 1] for j in origins])
    y = returns[origins + 1]
    return SupervisedSet(X=X, y=y, origins=origins, window=window)


def utc_iso(ms: int) -> str:
    from datetime import UTC, datetime

    return datetime.fromtimestamp(ms / 1000, tz=UTC).isoformat()


def describe(candles: Candles, path: Path = DATASET_PATH) -> dict:
    return {
        "path": str(Path(path).resolve().relative_to(REPO_ROOT))
        if Path(path).resolve().is_relative_to(REPO_ROOT)
        else str(path),
        "sha256": sha256_file(path),
        "symbol": "BTCUSDT",
        "interval": "1h",
        "candles": len(candles),
        "first_open_utc": utc_iso(int(candles.timestamps_ms[0])),
        "last_open_utc": utc_iso(int(candles.timestamps_ms[-1])),
        "close_min": float(candles.close.min()),
        "close_max": float(candles.close.max()),
        "hourly_log_return_std": float(
            np.std(np.log(candles.close[1:] / candles.close[:-1]))
        ),
        "provenance": (
            "Committed with the repository's initial commit; schema and values match "
            "Binance BTCUSDT 1h klines. Collection run not recorded: fixed "
            "historical sample, not a licensed benchmark."
        ),
    }


def finite(value: float) -> bool:
    return isinstance(value, float) and math.isfinite(value)
