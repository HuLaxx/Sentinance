"""Online, regime-adaptive market anomaly detection.

One pass over a price/volume stream, O(1) time and memory per symbol per tick.
Three detectors share the same robust state:

* ``return_shock``: a log return whose z-score against a fast, exponentially
  weighted volatility estimate exceeds ``return_z``. The scale adapts to the
  current volatility regime, so a 1% hourly move is an anomaly in a quiet
  market and ordinary in a volatile one. The fixed 5% rule in
  ``anomaly_detection.detect_price_spike`` cannot tell these apart.
* ``volume_burst``: log volume above its exponentially weighted mean by more
  than ``volume_z`` standard deviations (one-sided).
* ``volatility_regime_shift``: a one-sided CUSUM of squared returns
  standardised by a slow reference volatility. It accumulates evidence over
  several bars, so it detects a sustained rise in volatility that no single
  bar would flag.

Updates are clipped Huber-style at ``clip_z`` standard deviations, so one
outlier cannot inflate the volatility estimate and mask the next anomaly
(the evaluation measures this with an unclipped ablation). Each bar's CUSUM
contribution is capped at ``cusum_z2_cap`` (3 squared by default), so a single
spike and its reversal cannot add up to a regime alarm on their own: only a
run of large moves can.

The detector is a streaming component: it rejects non-finite or non-positive
inputs and out-of-order timestamps, ignores replayed timestamps idempotently,
counts every rejection, and can be checkpointed with ``snapshot`` and resumed
with ``restore`` without a new warm-up.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

RETURN_SHOCK = "return_shock"
VOLUME_BURST = "volume_burst"
VOLATILITY_REGIME_SHIFT = "volatility_regime_shift"
DETECTION_KINDS = (RETURN_SHOCK, VOLUME_BURST, VOLATILITY_REGIME_SHIFT)

SNAPSHOT_VERSION = 1


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds and memory of the detector, in bars and standard deviations."""

    warmup_bars: int = 48
    fast_half_life: float = 24.0
    slow_half_life: float = 168.0
    volume_half_life: float = 48.0
    return_z: float = 5.0
    volume_z: float = 4.0
    clip_z: float = 3.0
    cusum_drift: float = 0.5
    cusum_threshold: float = 12.0
    cusum_z2_cap: float = 9.0
    variance_floor: float = 1e-12

    def __post_init__(self) -> None:
        if self.warmup_bars < 2:
            raise ValueError("warmup_bars must be at least 2")
        for name in ("fast_half_life", "slow_half_life", "volume_half_life"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        for name in ("return_z", "volume_z", "clip_z", "cusum_threshold"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if self.cusum_drift < 0 or self.cusum_z2_cap <= 1:
            raise ValueError("cusum_drift must be >= 0 and cusum_z2_cap > 1")
        if not self.variance_floor > 0:
            raise ValueError("variance_floor must be positive")


@dataclass(frozen=True)
class Detection:
    """One anomaly raised on one tick."""

    symbol: str
    kind: str
    timestamp: float
    score: float
    threshold: float
    severity: str
    value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "kind": self.kind,
            "timestamp": self.timestamp,
            "score": round(self.score, 4),
            "threshold": self.threshold,
            "severity": self.severity,
            "value": self.value,
        }


def _alpha(half_life: float) -> float:
    return 1.0 - math.exp(math.log(0.5) / half_life)


def severity_for(score: float, threshold: float) -> str:
    """Map how far past its threshold a score is to an alert severity."""
    ratio = abs(score) / threshold
    if ratio >= 2.0:
        return "critical"
    if ratio >= 1.5:
        return "high"
    if ratio >= 1.2:
        return "medium"
    return "low"


@dataclass
class _Ewm:
    """Exponentially weighted mean and variance (West's incremental form)."""

    alpha: float
    mean: float = 0.0
    var: float = 0.0

    def update(self, x: float) -> None:
        delta = x - self.mean
        self.mean += self.alpha * delta
        self.var = (1.0 - self.alpha) * (self.var + self.alpha * delta * delta)

    def clipped(self, x: float, clip_z: float, floor: float) -> float:
        limit = clip_z * math.sqrt(max(self.var, floor))
        return self.mean + max(-limit, min(limit, x - self.mean))


@dataclass
class _Welford:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    @property
    def var(self) -> float:
        return self.m2 / (self.n - 1) if self.n > 1 else 0.0


@dataclass
class _SymbolState:
    last_timestamp: float | None = None
    last_price: float | None = None
    warm_returns: _Welford = field(default_factory=_Welford)
    warm_volume: _Welford = field(default_factory=_Welford)
    fast: _Ewm | None = None
    slow: _Ewm | None = None
    volume: _Ewm | None = None
    cusum: float = 0.0
    bars: int = 0


class OnlineAnomalyDetector:
    """Per-symbol streaming anomaly detector. Not thread-safe: one per consumer."""

    def __init__(self, config: DetectorConfig | None = None, max_symbols: int = 10_000):
        self.config = config or DetectorConfig()
        self.max_symbols = max_symbols
        self._states: dict[str, _SymbolState] = {}
        self.counters: dict[str, int] = {
            "accepted": 0,
            "rejected_invalid": 0,
            "rejected_out_of_order": 0,
            "ignored_duplicate": 0,
            **{f"alarms_{kind}": 0 for kind in DETECTION_KINDS},
        }

    # ------------------------------------------------------------------ input
    def update(
        self, symbol: str, timestamp: float, price: float, volume: float = 0.0
    ) -> list[Detection]:
        """Consume one bar or tick and return the anomalies it raises."""
        if not symbol or not all(math.isfinite(v) for v in (timestamp, price, volume)):
            self.counters["rejected_invalid"] += 1
            return []
        if price <= 0 or volume < 0:
            self.counters["rejected_invalid"] += 1
            return []
        state = self._states.get(symbol)
        if state is None:
            if len(self._states) >= self.max_symbols:
                raise OverflowError(f"more than {self.max_symbols} symbols")
            state = self._states[symbol] = _SymbolState()
        if state.last_timestamp is not None:
            if timestamp == state.last_timestamp:
                self.counters["ignored_duplicate"] += 1
                return []
            if timestamp < state.last_timestamp:
                self.counters["rejected_out_of_order"] += 1
                return []
        self.counters["accepted"] += 1
        previous = state.last_price
        state.last_timestamp, state.last_price = timestamp, price
        log_volume = math.log1p(volume)
        if previous is None:
            state.warm_volume.update(log_volume)
            return []
        log_return = math.log(price / previous)
        state.bars += 1
        if state.fast is None:
            self._warm(state, log_return, log_volume)
            return []
        detections = self._score(symbol, timestamp, state, log_return, log_volume)
        for detection in detections:
            self.counters[f"alarms_{detection.kind}"] += 1
        return detections

    def run(
        self, symbol: str, bars: Iterable[tuple[float, float, float]]
    ) -> list[tuple[int, Detection]]:
        """Replay ``(timestamp, price, volume)`` bars; return ``(index, detection)``."""
        out: list[tuple[int, Detection]] = []
        for index, (timestamp, price, volume) in enumerate(bars):
            out.extend(
                (index, d) for d in self.update(symbol, timestamp, price, volume)
            )
        return out

    # --------------------------------------------------------------- internals
    def _warm(self, state: _SymbolState, log_return: float, log_volume: float) -> None:
        cfg = self.config
        state.warm_returns.update(log_return)
        state.warm_volume.update(log_volume)
        if state.warm_returns.n < cfg.warmup_bars:
            return
        mean, var = (
            state.warm_returns.mean,
            max(state.warm_returns.var, cfg.variance_floor),
        )
        state.fast = _Ewm(_alpha(cfg.fast_half_life), mean, var)
        state.slow = _Ewm(_alpha(cfg.slow_half_life), mean, var)
        state.volume = _Ewm(
            _alpha(cfg.volume_half_life),
            state.warm_volume.mean,
            max(state.warm_volume.var, cfg.variance_floor),
        )

    def _score(
        self,
        symbol: str,
        timestamp: float,
        state: _SymbolState,
        log_return: float,
        log_volume: float,
    ) -> list[Detection]:
        cfg = self.config
        fast, slow, vol = state.fast, state.slow, state.volume
        assert fast is not None and slow is not None and vol is not None
        floor = cfg.variance_floor
        detections: list[Detection] = []

        z_return = (log_return - fast.mean) / math.sqrt(max(fast.var, floor))
        if abs(z_return) >= cfg.return_z:
            detections.append(
                Detection(
                    symbol,
                    RETURN_SHOCK,
                    timestamp,
                    z_return,
                    cfg.return_z,
                    severity_for(z_return, cfg.return_z),
                    log_return,
                )
            )

        z_volume = (log_volume - vol.mean) / math.sqrt(max(vol.var, floor))
        if z_volume >= cfg.volume_z:
            detections.append(
                Detection(
                    symbol,
                    VOLUME_BURST,
                    timestamp,
                    z_volume,
                    cfg.volume_z,
                    severity_for(z_volume, cfg.volume_z),
                    math.expm1(log_volume),
                )
            )

        z_slow = (log_return - slow.mean) / math.sqrt(max(slow.var, floor))
        increment = min(z_slow * z_slow, cfg.cusum_z2_cap) - 1.0 - cfg.cusum_drift
        state.cusum = max(0.0, state.cusum + increment)
        if state.cusum >= cfg.cusum_threshold:
            detections.append(
                Detection(
                    symbol,
                    VOLATILITY_REGIME_SHIFT,
                    timestamp,
                    state.cusum,
                    cfg.cusum_threshold,
                    severity_for(state.cusum, cfg.cusum_threshold),
                    math.sqrt(max(fast.var, floor)),
                )
            )
            # Accept the new regime: restart the evidence and lift the
            # reference to the current fast estimate so one shift alarms once
            # rather than on every bar until the slow average catches up.
            state.cusum = 0.0
            slow.var = max(slow.var, fast.var)

        fast.update(fast.clipped(log_return, cfg.clip_z, floor))
        slow.update(slow.clipped(log_return, cfg.clip_z, floor))
        vol.update(vol.clipped(log_volume, cfg.clip_z, floor))
        return detections

    # -------------------------------------------------------------- checkpoint
    def snapshot(self) -> dict[str, Any]:
        """JSON-serialisable state, for resuming after a restart."""
        return {
            "version": SNAPSHOT_VERSION,
            "config": asdict(self.config),
            "counters": dict(self.counters),
            "symbols": {
                symbol: asdict(state) for symbol, state in self._states.items()
            },
        }

    @classmethod
    def restore(
        cls, snapshot: dict[str, Any], max_symbols: int = 10_000
    ) -> OnlineAnomalyDetector:
        if snapshot.get("version") != SNAPSHOT_VERSION:
            raise ValueError(
                f"unsupported snapshot version {snapshot.get('version')!r}"
            )
        detector = cls(DetectorConfig(**snapshot["config"]), max_symbols=max_symbols)
        detector.counters.update(snapshot["counters"])
        for symbol, raw in snapshot["symbols"].items():
            state = _SymbolState(
                last_timestamp=raw["last_timestamp"],
                last_price=raw["last_price"],
                warm_returns=_Welford(**raw["warm_returns"]),
                warm_volume=_Welford(**raw["warm_volume"]),
                fast=_Ewm(**raw["fast"]) if raw["fast"] else None,
                slow=_Ewm(**raw["slow"]) if raw["slow"] else None,
                volume=_Ewm(**raw["volume"]) if raw["volume"] else None,
                cusum=raw["cusum"],
                bars=raw["bars"],
            )
            detector._states[symbol] = state
        return detector

    def symbols(self) -> list[str]:
        return sorted(self._states)


# Thresholds calibrated by ``evals/anomaly_eval.py`` on the first half of the
# pinned hourly BTCUSDT sample (semi-synthetic labels). A unit test re-runs the
# calibration and fails if these drift from what it selects.
HOURLY_BAR_CONFIG = DetectorConfig(return_z=7.0, volume_z=3.0, cusum_threshold=24.0)


def detect_last_bar(
    symbol: str,
    prices: Sequence[float],
    volumes: Sequence[float] | None = None,
    config: DetectorConfig | None = None,
) -> list[Detection]:
    """Replay a short history and return only the anomalies on its last bar.

    Used by the request/response path, which holds a price list rather than a
    stream. Returns nothing until the history covers the warm-up.
    """
    cfg = config or HOURLY_BAR_CONFIG
    if len(prices) < cfg.warmup_bars + 2:
        return []
    vols = list(volumes) if volumes is not None else [0.0] * len(prices)
    if len(vols) != len(prices):
        raise ValueError("prices and volumes must have the same length")
    detector = OnlineAnomalyDetector(cfg, max_symbols=1)
    last: list[Detection] = []
    for index, (price, volume) in enumerate(zip(prices, vols, strict=True)):
        last = detector.update(symbol, float(index), float(price), float(volume))
    return last


def with_overrides(config: DetectorConfig, **overrides: float) -> DetectorConfig:
    """Copy of ``config`` with some thresholds changed (used for calibration)."""
    return replace(config, **overrides)
