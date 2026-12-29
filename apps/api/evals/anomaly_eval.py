"""Labelled evaluation of market anomaly detectors on the pinned BTCUSDT sample.

Usage (from apps/api):
    python -m evals.anomaly_eval [--gate] [--output report.json] [--markdown report.md]

What it measures
----------------
The base series is the real, pinned 1,000-hour BTCUSDT sample in
``data/btc_training_data.json`` (2025-12-01 to 2026-01-12, SHA-256 checked).
Real data has no anomaly labels, so labelled anomalies are INJECTED into it
(semi-synthetic): one-bar price spikes that revert, persistent price jumps,
volume bursts, and 48-bar volatility regime shifts. Magnitudes are scaled to
the local volatility just before each injection, so they are neither trivially
large nor invisible.

The sample is split in time. Thresholds are calibrated on the first half with
calibration seeds; every reported number comes from the second half with
different seeds. Nothing is tuned on the test half.

Detectors compared on identical inputs:

* ``online``: ``online_anomaly.OnlineAnomalyDetector`` with calibrated thresholds.
* ``online_unclipped``: the same with clipping disabled (ablation for masking).
* ``static_z``: z-scores against the calibration half's global mean and
  standard deviation, with calibrated thresholds (no adaptation).
* ``heuristic``: the rules already shipped in ``anomaly_detection.py``, as
  shipped: a 5% bar move and volume above 3x its trailing 24-bar mean.

Scoring is event-level. An event is detected if any alarm falls in its window
(``[start, start + span + tolerance)``). An alarm counts as a true positive if
it falls in any injected window, otherwise a false positive. Alarms caused by
genuine anomalies in the real base series therefore count against precision:
the numbers are conservative. Clean-data alarm rates (no injections) are
reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import pairwise, product
from pathlib import Path
from typing import Any

from anomaly_detection import detect_price_spike, detect_volume_anomaly
from online_anomaly import (
    DETECTION_KINDS,
    DetectorConfig,
    OnlineAnomalyDetector,
    with_overrides,
)

API_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = API_DIR / "data" / "btc_training_data.json"
DATA_SHA256 = "43dd4dd00c22803c367a3b646f10b198d8dbaeb22059e0b32042a0fdfa717d8c"
THRESHOLDS_PATH = Path(__file__).with_name("anomaly_thresholds.json")

SPLIT = 500  # bars [0, 500) calibrate, [500, 1000) test
CALIBRATION_SEEDS = tuple(range(20))
TEST_SEEDS = tuple(range(1000, 1040))
EVENT_GAP = 64  # bars between injections, longer than the longest window
FIRST_EVENT = 72  # leave the 48-bar warm-up and some settled history clean
TOLERANCE = {
    "price_spike": 2,
    "price_jump": 2,
    "volume_burst": 2,
    "volatility_shift": 0,
}
SPAN = {"price_spike": 2, "price_jump": 1, "volume_burst": 1, "volatility_shift": 48}
EVENT_TYPES = tuple(SPAN)
# Which alarm kinds count as detecting each injected type. A volatility shift
# is a run of large moves, so return-shock alarms inside it are correct too.
MATCHES = {
    "price_spike": frozenset({"return_shock"}),
    "price_jump": frozenset({"return_shock"}),
    "volume_burst": frozenset({"volume_burst"}),
    "volatility_shift": frozenset({"volatility_regime_shift", "return_shock"}),
}

ONLINE_GRID = {
    "return_z": (4.0, 5.0, 6.0, 7.0, 8.0),
    "volume_z": (2.0, 2.5, 3.0, 3.5, 4.0),
    "cusum_threshold": (12.0, 18.0, 24.0, 36.0),
}
STATIC_GRID = {
    "return_z": (4.0, 5.0, 6.0, 7.0, 8.0),
    "volume_z": (2.0, 2.5, 3.0, 3.5, 4.0),
}


# ----------------------------------------------------------------- data
@dataclass(frozen=True)
class Series:
    timestamps: tuple[float, ...]
    prices: tuple[float, ...]
    volumes: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.prices)

    def window(self, start: int, stop: int) -> Series:
        return Series(
            self.timestamps[start:stop],
            self.prices[start:stop],
            self.volumes[start:stop],
        )


def load_sample(path: Path = DATA_PATH, expected_sha256: str = DATA_SHA256) -> Series:
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"sample digest {digest} does not match pinned {expected_sha256}"
        )
    rows = json.loads(content)
    timestamps = [row["timestamp"] / 1000.0 for row in rows]
    if any(b <= a for a, b in pairwise(timestamps)):
        raise ValueError("sample timestamps must be strictly increasing")
    return Series(
        tuple(timestamps),
        tuple(float(row["close"]) for row in rows),
        tuple(float(row["volume"]) for row in rows),
    )


# ------------------------------------------------------------ injection
@dataclass(frozen=True)
class Event:
    kind: str
    start: int
    magnitude: float

    @property
    def window(self) -> tuple[int, int]:
        return self.start, self.start + SPAN[self.kind] + TOLERANCE[self.kind]


def _local_sigma(returns: Sequence[float], index: int, lookback: int = 48) -> float:
    window = returns[max(0, index - lookback) : index]
    return statistics.pstdev(window) if len(window) > 1 else 0.0


def inject(series: Series, seed: int) -> tuple[Series, list[Event]]:
    """Inject labelled anomalies at random, non-overlapping positions."""
    rng = random.Random(seed)
    prices, volumes = list(series.prices), list(series.volumes)
    returns = [math.log(b / a) for a, b in pairwise(prices)]
    # returns[i] is the move into bar i + 1. Magnitudes are scaled to the real
    # series' local volatility, never to an earlier injection's.
    clean_returns = tuple(returns)
    events: list[Event] = []
    position = FIRST_EVENT + rng.randrange(0, 16)
    while position + EVENT_GAP <= len(prices):
        kind = rng.choice(EVENT_TYPES)
        sigma = _local_sigma(clean_returns, position - 1)
        sign = rng.choice((-1.0, 1.0))
        if kind == "price_spike":
            magnitude = rng.uniform(5.0, 10.0)
            returns[position - 1] += sign * magnitude * sigma
            returns[position] -= sign * magnitude * sigma
        elif kind == "price_jump":
            magnitude = rng.uniform(5.0, 10.0)
            returns[position - 1] += sign * magnitude * sigma
        elif kind == "volume_burst":
            magnitude = rng.uniform(4.0, 12.0)
            volumes[position] *= magnitude
        else:
            magnitude = rng.uniform(2.5, 4.0)
            for i in range(position - 1, min(position - 1 + SPAN[kind], len(returns))):
                returns[i] *= magnitude
        events.append(Event(kind, position, round(magnitude, 4)))
        position += EVENT_GAP + rng.randrange(0, 24)
    rebuilt = [prices[0]]
    for r in returns:
        rebuilt.append(rebuilt[-1] * math.exp(r))
    return Series(series.timestamps, tuple(rebuilt), tuple(volumes)), events


# ------------------------------------------------------------ detectors
Alarm = tuple[int, str]  # (bar index, kind)
DetectorFn = Callable[[Series], list[Alarm]]


def online_detector(config: DetectorConfig) -> DetectorFn:
    def run(series: Series) -> list[Alarm]:
        detector = OnlineAnomalyDetector(config, max_symbols=1)
        bars = zip(series.timestamps, series.prices, series.volumes, strict=True)
        return [(index, d.kind) for index, d in detector.run("BTCUSDT", bars)]

    return run


@dataclass(frozen=True)
class StaticStats:
    return_mean: float
    return_std: float
    volume_mean: float
    volume_std: float

    @classmethod
    def fit(cls, series: Series) -> StaticStats:
        returns = [math.log(b / a) for a, b in pairwise(series.prices)]
        log_volume = [math.log1p(v) for v in series.volumes]
        return cls(
            statistics.fmean(returns),
            statistics.pstdev(returns),
            statistics.fmean(log_volume),
            statistics.pstdev(log_volume),
        )


def static_detector(stats: StaticStats, return_z: float, volume_z: float) -> DetectorFn:
    def run(series: Series) -> list[Alarm]:
        alarms: list[Alarm] = []
        for i in range(1, len(series)):
            r = math.log(series.prices[i] / series.prices[i - 1])
            if abs(r - stats.return_mean) / stats.return_std >= return_z:
                alarms.append((i, "return_shock"))
            z_v = (math.log1p(series.volumes[i]) - stats.volume_mean) / stats.volume_std
            if z_v >= volume_z:
                alarms.append((i, "volume_burst"))
        return alarms

    return run


def heuristic_detector(series: Series, volume_lookback: int = 24) -> list[Alarm]:
    """The shipped rules from anomaly_detection.py, applied bar by bar."""
    alarms: list[Alarm] = []
    for i in range(1, len(series)):
        if detect_price_spike([series.prices[i - 1], series.prices[i]]):
            alarms.append((i, "return_shock"))
        history = series.volumes[max(0, i - volume_lookback) : i]
        if detect_volume_anomaly(series.volumes[i], sum(history) / len(history)):
            alarms.append((i, "volume_burst"))
    return alarms


# --------------------------------------------------------------- scoring
@dataclass
class Tally:
    alarms: int = 0
    true_alarms: int = 0
    events: int = 0
    detected: int = 0

    def add(self, other: Tally) -> None:
        self.alarms += other.alarms
        self.true_alarms += other.true_alarms
        self.events += other.events
        self.detected += other.detected

    @property
    def precision(self) -> float:
        return self.true_alarms / self.alarms if self.alarms else 0.0

    @property
    def recall(self) -> float:
        return self.detected / self.events if self.events else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def score(
    alarms: Sequence[Alarm], events: Sequence[Event]
) -> tuple[Tally, dict[str, Tally], dict[str, list[int]]]:
    """Type-aware event-level scoring.

    An alarm is a true positive only if it falls inside the window of an event
    whose type it can detect (``MATCHES``); a coincidental volume alarm during
    a volatility shift is a false positive. Returns totals, per-type tallies
    and per-type detection delays in bars.
    """
    true_alarms = sum(
        1
        for index, kind in alarms
        if any(
            kind in MATCHES[e.kind] and e.window[0] <= index < e.window[1]
            for e in events
        )
    )
    per_type: dict[str, Tally] = {kind: Tally() for kind in EVENT_TYPES}
    delays: dict[str, list[int]] = {kind: [] for kind in EVENT_TYPES}
    detected = 0
    for event in events:
        start, stop = event.window
        hits = sorted(
            index
            for index, kind in alarms
            if start <= index < stop and kind in MATCHES[event.kind]
        )
        per_type[event.kind].events += 1
        if hits:
            detected += 1
            per_type[event.kind].detected += 1
            delays[event.kind].append(hits[0] - event.start)
    total = Tally(len(alarms), true_alarms, len(events), detected)
    return total, per_type, delays


def evaluate(
    detector: DetectorFn, base: Series, seeds: Sequence[int]
) -> dict[str, Any]:
    clean_alarms = detector(base)
    clean_set = set(clean_alarms)
    total, per_type = Tally(), {kind: Tally() for kind in EVENT_TYPES}
    delays: dict[str, list[int]] = {kind: [] for kind in EVENT_TYPES}
    per_seed_f1: list[float] = []
    base_alarms = 0
    for seed in seeds:
        injected, events = inject(base, seed)
        alarms = detector(injected)
        seed_total, seed_types, seed_delays = score(alarms, events)
        total.add(seed_total)
        for kind, tally in seed_types.items():
            per_type[kind].add(tally)
        for kind, values in seed_delays.items():
            delays[kind].extend(values)
        per_seed_f1.append(seed_total.f1)
        # Alarms that also fire, identically, on the un-injected real series and
        # are not inside a matching injected window: real market behaviour whose
        # label is unknown rather than provably false.
        base_alarms += sum(
            1
            for alarm in alarms
            if alarm in clean_set
            and not any(
                alarm[1] in MATCHES[e.kind] and e.window[0] <= alarm[0] < e.window[1]
                for e in events
            )
        )
    known = total.alarms - base_alarms
    return {
        "precision": round(total.precision, 4),
        "precision_excluding_base_series_alarms": round(
            total.true_alarms / known if known else 0.0, 4
        ),
        "recall": round(total.recall, 4),
        "f1": round(total.f1, 4),
        "f1_seed_mean": round(statistics.fmean(per_seed_f1), 4),
        "f1_seed_std": round(statistics.pstdev(per_seed_f1), 4),
        "alarms": total.alarms,
        "true_alarms": total.true_alarms,
        "base_series_alarms": base_alarms,
        "events": total.events,
        "detected": total.detected,
        "recall_by_type": {k: round(t.recall, 4) for k, t in per_type.items()},
        "events_by_type": {k: t.events for k, t in per_type.items()},
        "delay_bars_median_by_type": {
            k: (statistics.median(v) if v else None) for k, v in delays.items()
        },
        "delay_bars_p90_by_type": {
            k: (round(_quantile(v, 0.9), 1) if v else None) for k, v in delays.items()
        },
        "clean_alarms": len(clean_alarms),
        "clean_alarms_per_1000_bars": round(1000 * len(clean_alarms) / len(base), 2),
        "per_seed_f1": [round(v, 4) for v in per_seed_f1],
    }


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


# ------------------------------------------------------------ calibration
def calibrate_online(
    base: Series, seeds: Sequence[int]
) -> tuple[DetectorConfig, float]:
    best: tuple[float, DetectorConfig] | None = None
    for values in product(*ONLINE_GRID.values()):
        config = with_overrides(
            DetectorConfig(), **dict(zip(ONLINE_GRID, values, strict=True))
        )
        f1 = evaluate(online_detector(config), base, seeds)["f1"]
        if best is None or f1 > best[0]:
            best = (f1, config)
    assert best is not None
    return best[1], best[0]


def calibrate_static(
    base: Series, stats: StaticStats, seeds: Sequence[int]
) -> tuple[dict[str, float], float]:
    best: tuple[float, dict[str, float]] | None = None
    for return_z, volume_z in product(*STATIC_GRID.values()):
        f1 = evaluate(static_detector(stats, return_z, volume_z), base, seeds)["f1"]
        if best is None or f1 > best[0]:
            best = (f1, {"return_z": return_z, "volume_z": volume_z})
    assert best is not None
    return best[1], best[0]


# ------------------------------------------------------------- real data
def real_data_alarms(
    config: DetectorConfig, series: Series, top: int = 10
) -> list[dict[str, Any]]:
    """Alarms on the unmodified sample, largest first, for a reader to check."""
    detector = OnlineAnomalyDetector(config, max_symbols=1)
    bars = zip(series.timestamps, series.prices, series.volumes, strict=True)
    rows: list[dict[str, Any]] = []
    for index, detection in detector.run("BTCUSDT", bars):
        move = math.log(series.prices[index] / series.prices[index - 1])
        rows.append(
            {
                "time_utc": datetime.fromtimestamp(
                    detection.timestamp, UTC
                ).isoformat(),
                "kind": detection.kind,
                "score": round(detection.score, 2),
                "bar_return_pct": round(100 * move, 3),
                "volume": round(series.volumes[index], 2),
            }
        )
    rows.sort(key=lambda row: -abs(row["score"]))
    return rows[:top]


# -------------------------------------------------------------- benchmark
def benchmark(symbols: int = 50, ticks_per_symbol: int = 4_000, seed: int = 7) -> dict:
    """In-process throughput on SYNTHETIC random-walk ticks, interleaved by symbol."""
    rng = random.Random(seed)
    prices = {f"SYM{i:03d}": 100.0 + i for i in range(symbols)}
    stream: list[tuple[str, float, float, float]] = []
    for t in range(ticks_per_symbol):
        for symbol, price in prices.items():
            prices[symbol] = price * math.exp(rng.gauss(0.0, 0.004))
            stream.append(
                (symbol, float(t), prices[symbol], rng.lognormvariate(5.0, 0.6))
            )
    detector = OnlineAnomalyDetector(DetectorConfig(), max_symbols=symbols)
    started = time.perf_counter()
    for symbol, timestamp, price, volume in stream:
        detector.update(symbol, timestamp, price, volume)
    elapsed = time.perf_counter() - started

    timed = OnlineAnomalyDetector(DetectorConfig(), max_symbols=symbols)
    latencies: list[int] = []
    clock = time.perf_counter_ns
    for symbol, timestamp, price, volume in stream:
        before = clock()
        timed.update(symbol, timestamp, price, volume)
        latencies.append(clock() - before)
    return {
        "ticks": len(stream),
        "symbols": symbols,
        "elapsed_s": round(elapsed, 4),
        "ticks_per_s": round(len(stream) / elapsed),
        "update_us_p50": round(_quantile(latencies, 0.50) / 1000, 2),
        "update_us_p95": round(_quantile(latencies, 0.95) / 1000, 2),
        "update_us_p99": round(_quantile(latencies, 0.99) / 1000, 2),
        "state_bytes_per_symbol_json": round(
            len(json.dumps(detector.snapshot()["symbols"])) / symbols
        ),
        "alarms_on_pure_random_walk": sum(
            v for k, v in detector.counters.items() if k.startswith("alarms_")
        ),
        "data": "SYNTHETIC Gaussian random walk, sigma 0.4% per tick, single thread",
    }


# -------------------------------------------------------------- reporting
def run_evaluation(include_benchmark: bool = True) -> dict[str, Any]:
    sample = load_sample()
    calibration, test = sample.window(0, SPLIT), sample.window(SPLIT, len(sample))
    online_config, online_calibration_f1 = calibrate_online(
        calibration, CALIBRATION_SEEDS
    )
    stats = StaticStats.fit(calibration)
    static_params, static_calibration_f1 = calibrate_static(
        calibration, stats, CALIBRATION_SEEDS
    )
    unclipped = with_overrides(online_config, clip_z=1e9)
    detectors: dict[str, DetectorFn] = {
        "online": online_detector(online_config),
        "online_unclipped": online_detector(unclipped),
        "static_z": static_detector(stats, **static_params),
        "heuristic": heuristic_detector,
    }
    results = {name: evaluate(fn, test, TEST_SEEDS) for name, fn in detectors.items()}
    wins = sum(
        a > b
        for a, b in zip(
            results["online"]["per_seed_f1"],
            results["heuristic"]["per_seed_f1"],
            strict=True,
        )
    )
    report: dict[str, Any] = {
        "dataset": {
            "path": "apps/api/data/btc_training_data.json",
            "sha256": DATA_SHA256,
            "bars": len(sample),
            "first_bar_utc": datetime.fromtimestamp(
                sample.timestamps[0], UTC
            ).isoformat(),
            "last_bar_utc": datetime.fromtimestamp(
                sample.timestamps[-1], UTC
            ).isoformat(),
            "calibration_bars": [0, SPLIT],
            "test_bars": [SPLIT, len(sample)],
            "labels": "SEMI-SYNTHETIC: anomalies injected into real hourly BTCUSDT bars",
        },
        "protocol": {
            "calibration_seeds": [CALIBRATION_SEEDS[0], CALIBRATION_SEEDS[-1]],
            "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
            "event_types": {
                k: {"span": SPAN[k], "tolerance": TOLERANCE[k]} for k in SPAN
            },
        },
        "calibration": {
            "online": {
                "return_z": online_config.return_z,
                "volume_z": online_config.volume_z,
                "cusum_threshold": online_config.cusum_threshold,
                "calibration_f1": online_calibration_f1,
            },
            "static_z": {**static_params, "calibration_f1": static_calibration_f1},
            "online_config": asdict(online_config),
        },
        "results": results,
        "online_beats_heuristic_seeds": wins,
        "seeds": len(TEST_SEEDS),
        "real_data_top_alarms": real_data_alarms(online_config, sample),
        "detection_kinds": list(DETECTION_KINDS),
    }
    if include_benchmark:
        report["benchmark"] = benchmark()
    return report


def apply_gate(report: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    online, heuristic = report["results"]["online"], report["results"]["heuristic"]

    def check(ok: bool, message: str) -> None:
        if not ok:
            failures.append(message)

    check(
        online["f1"] >= thresholds["min_f1"],
        f"online F1 {online['f1']} < {thresholds['min_f1']}",
    )
    check(
        online["precision"] >= thresholds["min_precision"],
        f"online precision {online['precision']} < {thresholds['min_precision']}",
    )
    for kind, floor in thresholds["min_recall_by_type"].items():
        value = online["recall_by_type"][kind]
        check(value >= floor, f"online recall for {kind} {value} < {floor}")
    margin = round(online["f1"] - heuristic["f1"], 4)
    check(
        margin >= thresholds["min_f1_margin_over_heuristic"],
        f"F1 margin over shipped heuristic {margin} < {thresholds['min_f1_margin_over_heuristic']}",
    )
    check(
        online["clean_alarms_per_1000_bars"]
        <= thresholds["max_clean_alarms_per_1000_bars"],
        f"clean-data alarms {online['clean_alarms_per_1000_bars']}/1000 bars > "
        f"{thresholds['max_clean_alarms_per_1000_bars']}",
    )
    check(
        report["online_beats_heuristic_seeds"]
        >= thresholds["min_seeds_beating_heuristic"],
        f"online beat the heuristic on {report['online_beats_heuristic_seeds']} seeds < "
        f"{thresholds['min_seeds_beating_heuristic']}",
    )
    bench = report.get("benchmark")
    if bench is not None:
        check(
            bench["ticks_per_s"] >= thresholds["min_ticks_per_s"],
            f"throughput {bench['ticks_per_s']} ticks/s < {thresholds['min_ticks_per_s']}",
        )
    return failures


def to_markdown(report: dict[str, Any]) -> str:
    ds, cal = report["dataset"], report["calibration"]
    intro = (
        f"Base series: real hourly BTCUSDT, {ds['bars']} bars ({ds['first_bar_utc'][:10]} to "
        f"{ds['last_bar_utc'][:10]}), SHA-256 `{ds['sha256'][:12]}`. Labels are "
        f"**semi-synthetic** (injected). Calibrated on bars {ds['calibration_bars']}, "
        f"tested on bars {ds['test_bars']} with {report['seeds']} unseen seeds."
    )
    header = (
        "| Detector | Precision | Precision excl. base-series alarms | Recall | "
        "F1 (seed mean ± sd) | Volatility-shift delay, median / p90 (bars) | "
        "Clean-data alarms / 1,000 bars |"
    )
    lines = [
        "### Anomaly detection: labelled evaluation",
        "",
        intro,
        "",
        header,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in report["results"].items():
        lines.append(
            f"| {name} | {r['precision']:.3f} | "
            f"{r['precision_excluding_base_series_alarms']:.3f} | {r['recall']:.3f} | "
            f"{r['f1']:.3f} ({r['f1_seed_mean']:.3f} ± {r['f1_seed_std']:.3f}) | "
            f"{r['delay_bars_median_by_type']['volatility_shift']} / "
            f"{r['delay_bars_p90_by_type']['volatility_shift']} | "
            f"{r['clean_alarms_per_1000_bars']} |"
        )
    lines += ["", "**Recall by injected type**", ""]
    types = list(report["results"]["online"]["recall_by_type"])
    lines.append("| Detector | " + " | ".join(types) + " |")
    lines.append("| --- |" + " ---: |" * len(types))
    for name, r in report["results"].items():
        cells = " | ".join(f"{r['recall_by_type'][t]:.3f}" for t in types)
        lines.append(f"| {name} | {cells} |")
    online_cal = cal["online"]
    calibration = (
        f"Calibrated online thresholds: return z {online_cal['return_z']}, volume z "
        f"{online_cal['volume_z']}, CUSUM h {online_cal['cusum_threshold']}. Static z: "
        f"return {cal['static_z']['return_z']}, volume {cal['static_z']['volume_z']}. "
        f"Online beat the shipped heuristic on {report['online_beats_heuristic_seeds']} of "
        f"{report['seeds']} test seeds."
    )
    lines += ["", calibration]
    bench = report.get("benchmark")
    if bench:
        throughput = (
            f"**Throughput ({bench['data']}):** {bench['ticks']:,} ticks over "
            f"{bench['symbols']} symbols at {bench['ticks_per_s']:,} ticks/s; per-update "
            f"p50 {bench['update_us_p50']} µs, p95 {bench['update_us_p95']} µs, p99 "
            f"{bench['update_us_p99']} µs; about {bench['state_bytes_per_symbol_json']} "
            "bytes of state per symbol."
        )
        lines += ["", throughput]
    gate = report.get("gate")
    if gate:
        lines += ["", f"**Gate:** {'passed' if not gate['failures'] else 'failed'}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gate", action="store_true", help="fail on threshold breaches"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--no-benchmark", action="store_true")
    args = parser.parse_args(argv)

    report = run_evaluation(include_benchmark=not args.no_benchmark)
    thresholds = json.loads(THRESHOLDS_PATH.read_text())
    failures = apply_gate(report, thresholds)
    report["gate"] = {
        "thresholds": thresholds,
        "failures": failures,
        "enforced": args.gate,
    }
    markdown = to_markdown(report)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.markdown:
        args.markdown.write_text(markdown)
    print(markdown)
    for failure in failures:
        print(f"GATE FAILURE: {failure}", file=sys.stderr)
    return 1 if failures and args.gate else 0


if __name__ == "__main__":
    raise SystemExit(main())
