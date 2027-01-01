"""Evaluate drift monitoring, the promotion gate and rollback on the pinned BTCUSDT sample.

Usage:
    python -m evals.drift_eval [--gate] [--no-benchmark]
        [--output report.json] [--markdown report.md]

Data: ``data/btc_training_data.json``, 1,000 real hourly BTCUSDT bars
(2025-12-01 09:00 to 2026-01-12 00:00 UTC), pinned by SHA-256. Bars 0-499 are
the training/reference period, bars 500-999 the holdout.

What is real and what is not:

* Forecast errors, the promotion-gate statistics and the real-data drift
  findings come from the real bars, unmodified.
* Drift detection power and the false-alarm rate use SEMI-SYNTHETIC windows:
  moving-block bootstrap resamples of real reference bars (so they share the
  reference distribution and its volatility clustering), with a known shift
  injected into some of them.
* Model degradation is SEMI-SYNTHETIC too: a known fault (stale input feed or
  a biased output) is injected into the real holdout forecasts at a known bar.
* Throughput timings are machine-dependent and excluded from the
  reproducibility check.

Every score except the timings is deterministic; CI runs the evaluation twice
and requires identical output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from drift_monitor import (
    FEATURES,
    DriftMonitor,
    PerformanceMonitor,
    bar_features,
    moving_block_bootstrap,
)
from forecast_model import ALPHAS, fit_model
from model_registry import ModelRegistry, PromotionPolicy

API_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = API_ROOT / "data" / "btc_training_data.json"
DATA_SHA256 = "43dd4dd00c22803c367a3b646f10b198d8dbaeb22059e0b32042a0fdfa717d8c"
THRESHOLDS_PATH = Path(__file__).with_name("drift_thresholds.json")

REFERENCE_END = 500  # bars [0, 500) train and reference; [500, 1000) holdout
TRAIN_END = 400  # forecast fit [2, 400), alpha selection [400, 500)
WINDOW = 168  # one week of hourly bars per drift assessment
ROLLING_REFERENCE = 336  # two weeks immediately before the window
BLOCK = 24  # one day per bootstrap block
CALIBRATION_SEED = 0
EVAL_SEED = 1_000_000  # independent stream for evaluation windows
NULL_WINDOWS = 300
POWER_WINDOWS = 100

# Injected feature shifts, applied to bootstrap windows of real reference rows.
SHIFTS: dict[str, tuple[float, ...]] = {
    "volatility_scale": (1.25, 1.5, 2.0),
    "volume_scale": (1.5, 2.0, 3.0),
    "trend_sigma": (0.25, 0.5, 1.0),
    "stale_fraction": (0.05, 0.10, 0.20),
}
# Injected serving faults in the holdout replay, starting at CHANGE_POINTS.
FAULTS: dict[str, tuple[float, ...]] = {
    "stale_input_bars": (1, 3, 6),
    "bias_sigma": (0.5, 1.0, 2.0),
}
CHANGE_POINTS = (100, 200, 300)  # holdout offsets where the fault begins


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_bars(path: Path = DATA_PATH, expected_sha256: str = DATA_SHA256) -> list[dict]:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("Pinned BTCUSDT sample does not match its SHA-256")
    bars: list[dict] = json.loads(content)
    return bars


def utc(bar: dict) -> str:
    return datetime.fromtimestamp(bar["timestamp"] / 1000, UTC).isoformat()


# ---------------------------------------------------------------------------
# Semi-synthetic feature windows
# ---------------------------------------------------------------------------

Rows = list[Sequence[float]]


def feature_rows(features: dict[str, list[float]]) -> Rows:
    return list(zip(*(features[name] for name in FEATURES), strict=True))


def as_features(rows: Sequence[Sequence[float]]) -> dict[str, list[float]]:
    return {name: [float(row[i]) for row in rows] for i, name in enumerate(FEATURES)}


def inject(
    rows: Sequence[Sequence[float]],
    kind: str,
    size: float,
    sigma: float,
    rng: random.Random,
) -> Rows:
    """Apply one known shift to feature rows (log_return, |r|, log1p(vol), log_range)."""
    out: Rows = []
    stale = set()
    if kind == "stale_fraction":
        stale = set(rng.sample(range(len(rows)), max(1, round(size * len(rows)))))
    for index, (ret, _, log_volume, log_range) in enumerate(rows):
        if kind == "volatility_scale":
            ret, log_range = ret * size, log_range * size
        elif kind == "volume_scale":
            log_volume = math.log1p(math.expm1(log_volume) * size)
        elif kind == "trend_sigma":
            ret = ret + size * sigma
        elif kind == "stale_fraction":
            if index in stale:  # frozen feed: flat bar, no trades
                ret, log_range, log_volume = 0.0, 0.0, 0.0
        else:
            raise ValueError(f"Unknown shift {kind}")
        out.append((ret, abs(ret), log_volume, log_range))
    return out


def evaluate_drift(bars: list[dict]) -> tuple[dict[str, Any], DriftMonitor]:
    reference = bars[:REFERENCE_END]
    calibrated = DriftMonitor.calibrate(
        reference, window=WINDOW, block=BLOCK, seed=CALIBRATION_SEED
    )
    textbook = DriftMonitor(reference, window=WINDOW)
    rows = feature_rows(calibrated.reference)
    sigma = statistics.pstdev(calibrated.reference["log_return"])
    monitors = {"calibrated": calibrated, "textbook": textbook}

    def alarm_rate(monitor: DriftMonitor, windows: list[Rows]) -> float:
        hits = sum(
            monitor.assess_features(as_features(w)).status == "drift" for w in windows
        )
        return hits / len(windows)

    rng = random.Random(EVAL_SEED)
    null = [
        moving_block_bootstrap(rows, WINDOW, BLOCK, rng) for _ in range(NULL_WINDOWS)
    ]
    result: dict[str, Any] = {
        "window_bars": WINDOW,
        "reference_bars": calibrated.reference_size,
        "bootstrap_block_bars": BLOCK,
        "null_windows": NULL_WINDOWS,
        "false_alarm_rate": {name: alarm_rate(m, null) for name, m in monitors.items()},
        "detection_rate": {},
        "thresholds": calibrated.thresholds_dict(),
    }
    for kind, sizes in SHIFTS.items():
        for size in sizes:
            base = [
                moving_block_bootstrap(rows, WINDOW, BLOCK, rng)
                for _ in range(POWER_WINDOWS)
            ]
            shifted = [inject(w, kind, size, sigma, rng) for w in base]
            result["detection_rate"][f"{kind}={size:g}"] = {
                name: alarm_rate(m, shifted) for name, m in monitors.items()
            }
    result["real_data"] = real_data_drift(bars, calibrated, textbook)
    return result, calibrated


def real_data_drift(
    bars: list[dict], calibrated: DriftMonitor, textbook: DriftMonitor
) -> dict[str, Any]:
    """Unmodified holdout weeks against the training reference and a rolling one."""
    starts = range(REFERENCE_END - 1, len(bars) - WINDOW, 12)
    windows = [bars[s : s + WINDOW + 1] for s in starts]
    fixed = [calibrated.assess(w) for w in windows]
    drifted: dict[str, int] = dict.fromkeys(FEATURES, 0)
    for report in fixed:
        for name in report.drifted_features:
            drifted[name] += 1
    rolling = []
    for s in starts:
        end = s + WINDOW + 1
        ref = bars[end - WINDOW - ROLLING_REFERENCE - 1 : end - WINDOW]
        monitor = DriftMonitor.calibrate(
            ref, window=WINDOW, block=BLOCK, seed=CALIBRATION_SEED
        )
        rolling.append(monitor.assess(bars[end - WINDOW - 1 : end]))
    holdout = bar_features(bars[REFERENCE_END - 1 :])
    return {
        "holdout_windows": len(windows),
        "stride_bars": 12,
        "vs_training_reference": {
            "calibrated_drift_windows": sum(r.status == "drift" for r in fixed),
            "textbook_drift_windows": sum(
                textbook.assess(w).status == "drift" for w in windows
            ),
            "drift_windows_by_feature": drifted,
        },
        "vs_rolling_two_week_reference": {
            "calibrated_drift_windows": sum(r.status == "drift" for r in rolling),
            "latest_status": rolling[-1].status,
        },
        "hourly_return_std": {
            "reference": statistics.pstdev(calibrated.reference["log_return"]),
            "holdout": statistics.pstdev(holdout["log_return"]),
        },
        "latest_window_vs_training_reference": fixed[-1].to_dict(),
    }


# ---------------------------------------------------------------------------
# Forecasters on hourly bars
# ---------------------------------------------------------------------------

Forecaster = Callable[[list[float], int], float]


def fit_ar1(logs: list[float], alpha: float, stop: int) -> tuple[float, float]:
    pairs = [(logs[i - 1] - logs[i - 2], logs[i] - logs[i - 1]) for i in range(2, stop)]
    return fit_model(pairs, alpha)


def select_alpha(logs: list[float], closes: list[float]) -> float:
    def validation_mae(alpha: float) -> float:
        intercept, slope = fit_ar1(logs, alpha, TRAIN_END)
        return statistics.fmean(
            abs(ar1(intercept, slope)(logs, i) - closes[i])
            for i in range(TRAIN_END, REFERENCE_END)
        )

    return min(ALPHAS, key=lambda a: (validation_mae(a), -a))


def ar1(intercept: float, slope: float, lag: int = 0) -> Forecaster:
    """One-step AR(1) on log returns; ``lag`` > 0 simulates a stale input feed."""

    def forecast(logs: list[float], i: int) -> float:
        j = i - lag
        return math.exp(logs[j - 1] + intercept + slope * (logs[j - 1] - logs[j - 2]))

    return forecast


def build_report(
    bars: list[dict],
    name: str,
    forecaster: Forecaster,
    *,
    test_start: int = REFERENCE_END,
    model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """An evaluation report in the schema ``forecast_model`` reports already use."""
    closes = [float(b["close"]) for b in bars]
    logs = [math.log(c) for c in closes]
    predictions: list[dict[str, Any]] = []
    for i in range(test_start, len(bars)):
        predictions.append(
            {
                "target_utc": utc(bars[i]),
                "history_through_utc": utc(bars[i - 1]),
                "actual": closes[i],
                "last_close": closes[i - 1],
                "moving_average": statistics.fmean(closes[i - 24 : i]),
                "ridge_ar1": forecaster(logs, i),
            }
        )
    metrics = {}
    for key in ("last_close", "moving_average", "ridge_ar1"):
        errors = [row[key] - row["actual"] for row in predictions]
        metrics[key] = {
            "count": len(errors),
            "mae": math.fsum(abs(e) for e in errors) / len(errors),
            "rmse": math.sqrt(math.fsum(e * e for e in errors) / len(errors)),
            "mean_error": math.fsum(errors) / len(errors),
        }
    return {
        "version": name,
        "evaluation": "hourly_one_step_observed_history_v1",
        "source": "binance_klines_1h_sample",
        "symbol": "BTCUSDT",
        "dataset_sha256": DATA_SHA256,
        "split": {
            "train_rows": TRAIN_END,
            "validation_rows": REFERENCE_END - TRAIN_END,
            "test_rows": len(predictions),
            "test_start_utc": predictions[0]["target_utc"],
            "test_end_utc": predictions[-1]["target_utc"],
        },
        "model": model or {},
        "test_metrics": metrics,
        "predictions": predictions,
        "limitation": "Historical one-step replay on one symbol; not a trading signal.",
    }


# ---------------------------------------------------------------------------
# Performance monitoring under injected faults
# ---------------------------------------------------------------------------


def replay(
    bars: list[dict],
    forecaster: Forecaster,
    monitor: PerformanceMonitor,
    start: int,
    *,
    fault: tuple[str, float, int] | None = None,
    sigma: float = 0.0,
) -> PerformanceMonitor:
    closes = [float(b["close"]) for b in bars]
    logs = [math.log(c) for c in closes]
    for offset, i in enumerate(range(start, len(bars))):
        value = forecaster(logs, i)
        if fault is not None and offset >= fault[2]:
            kind, size, _ = fault
            if kind == "stale_input_bars":
                value = forecaster(logs, i - int(size))
            elif kind == "bias_sigma":
                value *= math.exp(size * sigma)
            else:
                raise ValueError(f"Unknown fault {kind}")
        monitor.update(closes[i], value, closes[i - 1])
    return monitor


def evaluate_performance(
    bars: list[dict], forecaster: Forecaster, sigma: float
) -> dict:
    clean_holdout = replay(bars, forecaster, PerformanceMonitor(), REFERENCE_END)
    clean_in_sample = replay(bars, forecaster, PerformanceMonitor(), 8)
    results: dict[str, Any] = {
        "config": {
            "delta": PerformanceMonitor().delta,
            "threshold": PerformanceMonitor().threshold,
            "warmup": PerformanceMonitor().warmup,
        },
        "clean": {
            "holdout_bars": clean_holdout.observations,
            "holdout_false_alarms": int(clean_holdout.alarm_at is not None),
            "reference_period_bars": clean_in_sample.observations,
            "reference_period_false_alarms": int(clean_in_sample.alarm_at is not None),
            "holdout_max_page_hinkley": round(clean_holdout.status().page_hinkley, 6),
        },
        "faults": {},
    }
    for kind, sizes in FAULTS.items():
        for size in sizes:
            detected, delays, early = 0, [], 0
            for change in CHANGE_POINTS:
                monitor = replay(
                    bars,
                    forecaster,
                    PerformanceMonitor(),
                    REFERENCE_END,
                    fault=(kind, size, change),
                    sigma=sigma,
                )
                if monitor.alarm_at is None:
                    continue
                if monitor.alarm_at <= change:
                    early += 1
                else:
                    detected += 1
                    delays.append(monitor.alarm_at - change)
            results["faults"][f"{kind}={size:g}"] = {
                "runs": len(CHANGE_POINTS),
                "detected": detected,
                "alarms_before_fault": early,
                "median_delay_bars": statistics.median(delays) if delays else None,
                "max_delay_bars": max(delays) if delays else None,
            }
    return results


# ---------------------------------------------------------------------------
# Registry lifecycle
# ---------------------------------------------------------------------------


def lifecycle(
    bars: list[dict], drift_monitor: DriftMonitor
) -> tuple[dict, dict[str, Any]]:
    closes = [float(b["close"]) for b in bars]
    logs = [math.log(c) for c in closes]
    sigma = statistics.pstdev(drift_monitor.reference["log_return"])
    alpha = select_alpha(logs, closes)
    intercept, slope = fit_ar1(logs, alpha, REFERENCE_END)
    drift_mean = statistics.fmean(
        logs[i] - logs[i - 1] for i in range(1, REFERENCE_END)
    )  # intercept-only log-return drift model
    reports = {
        "drift_v1": build_report(
            bars,
            "log_return_drift_v1",
            ar1(drift_mean, 0.0),
            model={"intercept": drift_mean},
        ),
        "ridge_ar1_v2": build_report(
            bars,
            "ridge_log_return_ar1_v2",
            ar1(intercept, slope),
            model={"alpha": alpha, "intercept": intercept, "slope": slope},
        ),
        "ridge_ar1_stale_feed": build_report(
            bars,
            "ridge_log_return_ar1_v2_stale3",
            ar1(intercept, slope, lag=3),
            model={"alpha": alpha, "input_lag_bars": 3},
        ),
        "ridge_ar1_other_window": build_report(
            bars,
            "ridge_log_return_ar1_v2",
            ar1(intercept, slope),
            test_start=600,
            model={"alpha": alpha},
        ),
    }
    rng = random.Random(EVAL_SEED + 7)
    rows = feature_rows(drift_monitor.reference)
    shocked = inject(
        moving_block_bootstrap(rows, WINDOW, BLOCK, rng),
        "volatility_scale",
        2.0,
        0,
        rng,
    )
    shocked_status = drift_monitor.assess_features(as_features(shocked)).status
    latest_ref = bars[-WINDOW - ROLLING_REFERENCE - 1 : -WINDOW]
    live_status = (
        DriftMonitor.calibrate(
            latest_ref, window=WINDOW, block=BLOCK, seed=CALIBRATION_SEED
        )
        .assess(bars[-WINDOW - 1 :])
        .status
    )
    policy = PromotionPolicy()
    steps: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        registry = ModelRegistry(Path(tmp))
        ids = {k: registry.register(r, actor="ci-eval") for k, r in reports.items()}

        def attempt(label: str, key: str, drift_status: str) -> None:
            decision = registry.promote(
                ids[key], policy, actor="ci-eval", drift_status=drift_status
            )
            steps.append(
                {
                    "step": label,
                    "model": key,
                    "drift_status": drift_status,
                    "approved": decision.approved,
                    "failed_checks": [
                        c["check"] for c in decision.checks if not c["passed"]
                    ],
                    "statistics": decision.statistics,
                    "production_after": _name(ids, registry.production()),
                }
            )

        attempt("promote first model", "drift_v1", live_status)
        attempt(
            "challenger with a stale input feed", "ridge_ar1_stale_feed", live_status
        )
        attempt(
            "challenger scored on another window", "ridge_ar1_other_window", live_status
        )
        attempt(
            "challenger during injected volatility shock",
            "ridge_ar1_v2",
            shocked_status,
        )
        attempt("challenger in the live regime", "ridge_ar1_v2", live_status)

        monitor = replay(
            bars,
            ar1(intercept, slope),
            PerformanceMonitor(),
            REFERENCE_END,
            fault=("stale_input_bars", 3, 200),
            sigma=sigma,
        )
        restored = None
        if monitor.alarm_at is not None:
            restored = registry.rollback(
                actor="ci-eval",
                reason=f"performance monitor degraded at holdout bar {monitor.alarm_at}",
            )
        steps.append(
            {
                "step": "serving fault (3-bar stale feed from holdout bar 200)",
                "model": "ridge_ar1_v2",
                "alarm_at_holdout_bar": monitor.alarm_at,
                "rolled_back_to": _name(ids, restored),
                "production_after": _name(ids, registry.production()),
            }
        )
        audit = registry.verify()
        tampered = tamper_detected(registry)
    summary = {
        "selected_alpha": alpha,
        "live_drift_status": live_status,
        "injected_shock_drift_status": shocked_status,
        "test_mae": {
            key: report["test_metrics"]["ridge_ar1"]["mae"]
            for key, report in reports.items()
        },
        "last_close_mae": reports["drift_v1"]["test_metrics"]["last_close"]["mae"],
        "moving_average_24_mae": reports["drift_v1"]["test_metrics"]["moving_average"][
            "mae"
        ],
        "steps": steps,
        "audit_events": audit["events"],
        "audit_verified": True,
        "tampering_detected": tampered,
    }
    return summary, reports


def _name(ids: dict[str, str], version: str | None) -> str | None:
    return next((k for k, v in ids.items() if v == version), None)


def tamper_detected(registry: ModelRegistry) -> bool:
    lines = registry.audit_path.read_text().splitlines()
    original = "\n".join(lines) + "\n"
    record = json.loads(lines[1])
    record["details"]["model_version"] = "edited"
    lines[1] = json.dumps(record, sort_keys=True, separators=(",", ":"))
    registry.audit_path.write_text("\n".join(lines) + "\n")
    try:
        registry.verify()
    except ValueError:
        return True
    finally:
        registry.audit_path.write_text(original)
    return False


# ---------------------------------------------------------------------------
# Benchmark, gate, report
# ---------------------------------------------------------------------------


def benchmark(bars: list[dict], monitor: DriftMonitor, forecaster: Forecaster) -> dict:
    window = bars[-WINDOW - 1 :]
    timings = []
    for _ in range(50):
        started = time.perf_counter()
        monitor.assess(window)
        timings.append((time.perf_counter() - started) * 1000)
    timings.sort()
    closes = [float(b["close"]) for b in bars]
    logs = [math.log(c) for c in closes]
    values = [
        (closes[i], forecaster(logs, i), closes[i - 1]) for i in range(2, len(bars))
    ]
    performance = PerformanceMonitor()
    repeats = 100
    started = time.perf_counter()
    for _ in range(repeats):
        performance = PerformanceMonitor()
        for actual, model, naive in values:
            performance.update(actual, model, naive)
    elapsed = time.perf_counter() - started
    started = time.perf_counter()
    DriftMonitor.calibrate(bars[:REFERENCE_END], window=WINDOW, block=BLOCK, seed=1)
    calibration = time.perf_counter() - started
    return {
        "drift_assess_ms": {
            "p50": statistics.median(timings),
            "p95": timings[int(0.95 * len(timings)) - 1],
            "runs": len(timings),
        },
        "calibration_seconds": calibration,
        "performance_updates_per_second": repeats * len(values) / elapsed,
        "note": "Machine-dependent wall-clock timings; excluded from reproducibility.",
    }


def apply_gate(report: dict[str, Any], floors: dict[str, Any]) -> list[str]:
    failures = []
    drift, perf, life = report["drift"], report["performance"], report["lifecycle"]
    if (
        drift["false_alarm_rate"]["calibrated"]
        > floors["max_calibrated_false_alarm_rate"]
    ):
        failures.append("calibrated drift false-alarm rate above ceiling")
    for shift, minimum in floors["min_detection_rate"].items():
        if drift["detection_rate"][shift]["calibrated"] < minimum:
            failures.append(f"detection rate for {shift} below {minimum}")
    if (
        perf["clean"]["holdout_false_alarms"]
        or perf["clean"]["reference_period_false_alarms"]
    ):
        failures.append("performance monitor alarmed on clean replay")
    for fault, spec in floors["faults"].items():
        row = perf["faults"][fault]
        if row["detected"] < spec["min_detected"] or row["alarms_before_fault"]:
            failures.append(f"fault {fault} detected {row['detected']}/{row['runs']}")
        elif (
            row["max_delay_bars"] is not None
            and row["max_delay_bars"] > spec["max_delay_bars"]
        ):
            failures.append(
                f"fault {fault} detection too slow ({row['max_delay_bars']} bars)"
            )
    expected = floors["lifecycle_approvals"]
    actual = [step["approved"] for step in life["steps"] if "approved" in step]
    if actual != expected:
        failures.append(f"gate decisions {actual} differ from expected {expected}")
    last = life["steps"][-1]
    if last["rolled_back_to"] != floors["rollback_target"]:
        failures.append("rollback did not restore the previous production model")
    if not life["audit_verified"] or not life["tampering_detected"]:
        failures.append("audit log verification failed")
    return failures


def run(benchmark_enabled: bool = True) -> dict[str, Any]:
    bars = load_bars()
    drift, monitor = evaluate_drift(bars)
    life, reports = lifecycle(bars, monitor)
    model = reports["ridge_ar1_v2"]["model"]
    forecaster = ar1(model["intercept"], model["slope"])
    sigma = statistics.pstdev(monitor.reference["log_return"])
    report: dict[str, Any] = {
        "dataset": {
            "path": "apps/api/data/btc_training_data.json",
            "sha256": DATA_SHA256,
            "bars": len(bars),
            "first_utc": utc(bars[0]),
            "last_utc": utc(bars[-1]),
            "reference_bars": REFERENCE_END,
            "holdout_bars": len(bars) - REFERENCE_END,
        },
        "drift": drift,
        "performance": evaluate_performance(bars, forecaster, sigma),
        "lifecycle": life,
    }
    if benchmark_enabled:
        report["benchmark"] = benchmark(bars, monitor, forecaster)
    return report


def _pct(value: float) -> str:
    return f"{value:.1%}"


def markdown(report: dict[str, Any]) -> str:
    drift, perf, life = report["drift"], report["performance"], report["lifecycle"]
    lines = [
        "### Feature drift (SEMI-SYNTHETIC windows: block-bootstrapped real reference bars)",
        "",
        (
            f"Window {drift['window_bars']} h, reference {drift['reference_bars']} h, "
            f"{drift['null_windows']} null windows, 100 windows per shift."
        ),
        "",
        "| Shift | Calibrated | Textbook (PSI 0.25, KS p<0.01) |",
        "| --- | ---: | ---: |",
        (
            f"| none (false-alarm rate) | {_pct(drift['false_alarm_rate']['calibrated'])} | "
            f"{_pct(drift['false_alarm_rate']['textbook'])} |"
        ),
    ]
    for shift, rates in drift["detection_rate"].items():
        lines.append(
            f"| {shift} | {_pct(rates['calibrated'])} | {_pct(rates['textbook'])} |"
        )
    real = drift["real_data"]
    fixed = real["vs_training_reference"]
    rolling = real["vs_rolling_two_week_reference"]
    std = real["hourly_return_std"]
    lines += [
        "",
        (
            f"**Real holdout (unmodified):** {fixed['calibrated_drift_windows']}/"
            f"{real['holdout_windows']} weekly windows drift from the training reference "
            f"(by feature: {fixed['drift_windows_by_feature']}); hourly return std fell from "
            f"{std['reference']:.5f} to {std['holdout']:.5f}. Against a rolling two-week "
            f"reference, {rolling['calibrated_drift_windows']}/{real['holdout_windows']} drift; "
            f"latest status `{rolling['latest_status']}`."
        ),
        "",
        "### Forecast performance monitor (SEMI-SYNTHETIC faults in the real holdout replay)",
        "",
        (
            f"Clean replay: {perf['clean']['holdout_false_alarms']} alarms in "
            f"{perf['clean']['holdout_bars']} holdout bars, "
            f"{perf['clean']['reference_period_false_alarms']} in "
            f"{perf['clean']['reference_period_bars']} reference-period bars."
        ),
        "",
        "| Fault | Detected | Alarms before fault | Median delay (bars) | Max delay |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for fault, row in perf["faults"].items():
        lines.append(
            f"| {fault} | {row['detected']}/{row['runs']} | {row['alarms_before_fault']} | "
            f"{row['median_delay_bars']} | {row['max_delay_bars']} |"
        )
    lines += [
        "",
        "### Registry lifecycle (real holdout forecasts)",
        "",
        f"Test MAE (USD, 500 hourly bars): last close {life['last_close_mae']:.2f}, "
        f"24 h moving average {life['moving_average_24_mae']:.2f}, "
        + ", ".join(f"{k} {v:.2f}" for k, v in life["test_mae"].items())
        + ".",
        "",
        "| Step | Approved | Failed checks | Production after |",
        "| --- | --- | --- | --- |",
    ]
    for step in life["steps"]:
        if "approved" in step:
            lines.append(
                f"| {step['step']} | {step['approved']} | "
                f"{', '.join(step['failed_checks']) or '-'} | {step['production_after']} |"
            )
        else:
            lines.append(
                f"| {step['step']} | alarm at bar {step['alarm_at_holdout_bar']} | "
                f"rolled back to {step['rolled_back_to']} | {step['production_after']} |"
            )
    lines += [
        "",
        (
            f"Audit log: {life['audit_events']} hash-chained events verified; "
            f"an edited event {'was' if life['tampering_detected'] else 'was NOT'} detected."
        ),
    ]
    if "benchmark" in report:
        bench = report["benchmark"]
        lines += [
            "",
            (
                f"**Throughput (this runner):** drift assessment p50 "
                f"{bench['drift_assess_ms']['p50']:.2f} ms, p95 {bench['drift_assess_ms']['p95']:.2f} ms "
                f"per {WINDOW}-bar window; calibration {bench['calibration_seconds']:.2f} s; "
                f"performance monitor {bench['performance_updates_per_second']:,.0f} updates/s."
            ),
        ]
    if report.get("gate"):
        gate = report["gate"]
        lines += ["", f"**Gate:** {'passed' if not gate['failures'] else 'FAILED'}"]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--no-benchmark", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    report = run(benchmark_enabled=not args.no_benchmark)
    if args.gate:
        floors = json.loads(THRESHOLDS_PATH.read_text())
        report["gate"] = {"floors": floors, "failures": apply_gate(report, floors)}
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n")
    rendered = markdown(report)
    if args.markdown:
        args.markdown.write_text(rendered)
    print(rendered)
    if args.gate and report["gate"]["failures"]:
        for failure in report["gate"]["failures"]:
            print(f"GATE FAILURE: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
