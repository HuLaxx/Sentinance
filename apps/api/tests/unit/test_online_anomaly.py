"""Behavioural tests for the online, regime-adaptive anomaly detector."""

import json
import math
import random

import pytest

from anomaly_detection import STATISTICAL_DESCRIPTIONS, run_anomaly_detection
from online_anomaly import (
    HOURLY_BAR_CONFIG,
    RETURN_SHOCK,
    VOLATILITY_REGIME_SHIFT,
    VOLUME_BURST,
    DetectorConfig,
    OnlineAnomalyDetector,
    detect_last_bar,
    severity_for,
    with_overrides,
)

SIGMA = 0.001


def alternating_prices(
    n: int, sigma: float = SIGMA, start: float = 100.0
) -> list[float]:
    """Returns alternate exactly +sigma / -sigma: a known, constant volatility."""
    prices = [start]
    for i in range(n - 1):
        prices.append(prices[-1] * math.exp(sigma if i % 2 == 0 else -sigma))
    return prices


def feed(detector, prices, volumes=None, symbol="BTCUSDT"):
    volumes = volumes or [100.0] * len(prices)
    return [
        (i, d)
        for i, (p, v) in enumerate(zip(prices, volumes, strict=True))
        for d in detector.update(symbol, float(i), p, v)
    ]


def kinds(hits):
    return [d.kind for _, d in hits]


# ------------------------------------------------------------------ config
@pytest.mark.parametrize(
    "overrides",
    [
        {"warmup_bars": 1},
        {"fast_half_life": 0},
        {"return_z": -1},
        {"cusum_threshold": 0},
        {"cusum_drift": -0.1},
        {"cusum_z2_cap": 1.0},
        {"variance_floor": 0},
    ],
)
def test_invalid_config_is_rejected(overrides):
    with pytest.raises(ValueError):
        DetectorConfig(**overrides)


@pytest.mark.parametrize(
    ("score", "expected"),
    [(5.0, "low"), (6.0, "medium"), (7.5, "high"), (-10.0, "critical")],
)
def test_severity_scales_with_distance_past_threshold(score, expected):
    assert severity_for(score, 5.0) == expected


# --------------------------------------------------------------- detection
def test_no_alarms_during_warm_up_even_for_huge_moves():
    detector = OnlineAnomalyDetector(DetectorConfig(warmup_bars=48))
    prices = alternating_prices(40)
    prices[20] *= 1.5
    assert feed(detector, prices) == []


def test_return_shock_is_flagged_with_sign_and_severity():
    detector = OnlineAnomalyDetector(DetectorConfig(return_z=5.0))
    prices = alternating_prices(120)
    shocked = prices[:100] + [p * math.exp(-12 * SIGMA) for p in prices[100:]]
    hits = feed(detector, shocked)
    assert [(i, d.kind) for i, d in hits] == [(100, RETURN_SHOCK)]
    detection = hits[0][1]
    assert detection.score < -5.0
    assert detection.severity in {"high", "critical"}
    assert detection.value == pytest.approx(
        -13 * SIGMA
    )  # -12 sigma shock on a -1 sigma bar


def test_same_move_is_anomalous_in_a_quiet_regime_only():
    move = 0.01  # a 1% bar
    quiet = alternating_prices(100, sigma=0.001)
    volatile = alternating_prices(100, sigma=0.008)
    flagged = {}
    for name, prices in (("quiet", quiet), ("volatile", volatile)):
        detector = OnlineAnomalyDetector(DetectorConfig(return_z=5.0))
        hits = feed(detector, prices + [prices[-1] * math.exp(move)])
        flagged[name] = RETURN_SHOCK in kinds(hits)
    assert flagged == {"quiet": True, "volatile": False}


def test_volume_burst_is_one_sided():
    rng = random.Random(3)
    volumes = [100.0 * math.exp(rng.gauss(0, 0.2)) for _ in range(100)]
    prices = alternating_prices(101)
    burst = OnlineAnomalyDetector(DetectorConfig(volume_z=4.0))
    assert VOLUME_BURST in kinds(feed(burst, prices, volumes + [100.0 * 20]))
    drought = OnlineAnomalyDetector(DetectorConfig(volume_z=4.0))
    assert VOLUME_BURST not in kinds(feed(drought, prices, volumes + [100.0 / 20]))


def test_volatility_regime_shift_is_detected_within_a_few_bars():
    rng = random.Random(11)
    prices = [100.0]
    for i in range(400):
        sigma = SIGMA if i < 200 else 4 * SIGMA
        prices.append(prices[-1] * math.exp(rng.gauss(0, sigma)))
    detector = OnlineAnomalyDetector(
        DetectorConfig(return_z=50.0, cusum_threshold=24.0)
    )
    hits = [
        (i, d) for i, d in feed(detector, prices) if d.kind == VOLATILITY_REGIME_SHIFT
    ]
    assert hits, "regime shift not detected"
    first = hits[0][0]
    assert 200 < first <= 215, first
    assert all(i > 200 for i, _ in hits)


def test_one_spike_and_its_reversal_do_not_raise_a_regime_alarm():
    """Regression: uncapped CUSUM input let a two-bar spike trip the regime alarm."""
    prices = alternating_prices(150)
    spiked = list(prices)
    spiked[100] = prices[100] * math.exp(15 * SIGMA)  # up 15 sigma, then straight back
    detector = OnlineAnomalyDetector(DetectorConfig(return_z=5.0, cusum_threshold=24.0))
    hits = feed(detector, spiked)
    assert RETURN_SHOCK in kinds(hits)
    assert VOLATILITY_REGIME_SHIFT not in kinds(hits)


def test_clipping_prevents_one_outlier_masking_the_next():
    prices = alternating_prices(140)
    shocked = list(prices)
    for at in (100, 104):  # two 8-sigma jumps, four bars apart
        for j in range(at, len(shocked)):
            shocked[j] *= math.exp(8 * SIGMA)
    clipped = OnlineAnomalyDetector(DetectorConfig(return_z=5.0))
    unclipped = OnlineAnomalyDetector(DetectorConfig(return_z=5.0, clip_z=1e9))
    clipped_hits = [i for i, d in feed(clipped, shocked) if d.kind == RETURN_SHOCK]
    unclipped_hits = [i for i, d in feed(unclipped, shocked) if d.kind == RETURN_SHOCK]
    assert clipped_hits == [100, 104]
    assert unclipped_hits == [100]


# --------------------------------------------------------- stream hygiene
def test_invalid_out_of_order_and_duplicate_ticks_are_counted_not_scored():
    detector = OnlineAnomalyDetector()
    assert detector.update("BTCUSDT", 10.0, 100.0, 1.0) == []
    detector.update("BTCUSDT", 10.0, 999.0, 1.0)  # replay of the same timestamp
    detector.update("BTCUSDT", 9.0, 100.0, 1.0)  # late
    for bad in [
        ("BTCUSDT", 11.0, math.nan, 1.0),
        ("BTCUSDT", 11.0, -1.0, 1.0),
        ("BTCUSDT", 11.0, 100.0, -5.0),
        ("BTCUSDT", math.inf, 100.0, 1.0),
        ("", 11.0, 100.0, 1.0),
    ]:
        assert detector.update(*bad) == []
    assert detector.counters["accepted"] == 1
    assert detector.counters["ignored_duplicate"] == 1
    assert detector.counters["rejected_out_of_order"] == 1
    assert detector.counters["rejected_invalid"] == 5


def test_symbols_are_isolated_and_bounded():
    detector = OnlineAnomalyDetector(DetectorConfig(return_z=5.0), max_symbols=2)
    calm = alternating_prices(120)
    shocked = calm[:100] + [p * 1.05 for p in calm[100:]]
    for i, (a, b) in enumerate(zip(calm, shocked, strict=True)):
        assert all(d.symbol == "B" for d in detector.update("B", float(i), b, 1.0))
        assert detector.update("A", float(i), a, 1.0) == []
    assert detector.symbols() == ["A", "B"]
    with pytest.raises(OverflowError):
        detector.update("C", 0.0, 1.0, 1.0)


def test_snapshot_restore_resumes_with_identical_detections():
    rng = random.Random(5)
    prices, volumes = [100.0], [100.0]
    for i in range(600):
        sigma = SIGMA * (3 if 300 <= i < 360 else 1)
        jump = 10 * SIGMA if i in (150, 450) else 0.0
        prices.append(prices[-1] * math.exp(rng.gauss(0, sigma) + jump))
        volumes.append(100.0 * math.exp(rng.gauss(0, 0.3)) * (15 if i == 500 else 1))
    config = with_overrides(DetectorConfig(), return_z=5.0)
    uninterrupted = feed(OnlineAnomalyDetector(config), prices, volumes)
    assert {d.kind for _, d in uninterrupted} == {
        RETURN_SHOCK,
        VOLUME_BURST,
        VOLATILITY_REGIME_SHIFT,
    }

    first = OnlineAnomalyDetector(config)
    head = feed(first, prices[:320], volumes[:320])
    snapshot = json.loads(json.dumps(first.snapshot()))  # through JSON, as a checkpoint
    resumed = OnlineAnomalyDetector.restore(snapshot)
    tail = [
        (i, d)
        for i in range(320, len(prices))
        for d in resumed.update("BTCUSDT", float(i), prices[i], volumes[i])
    ]
    assert head + tail == uninterrupted
    assert resumed.counters["accepted"] == len(prices)


def test_restore_rejects_unknown_snapshot_versions():
    snapshot = OnlineAnomalyDetector().snapshot()
    snapshot["version"] = 99
    with pytest.raises(ValueError, match="unsupported snapshot version"):
        OnlineAnomalyDetector.restore(snapshot)


# --------------------------------------------------- request/response path
def test_detect_last_bar_needs_the_warm_up_and_matching_lengths():
    prices = alternating_prices(HOURLY_BAR_CONFIG.warmup_bars + 1)
    assert detect_last_bar("BTCUSDT", prices) == []
    with pytest.raises(ValueError, match="same length"):
        detect_last_bar("BTCUSDT", alternating_prices(80), [1.0] * 79)


def test_detect_last_bar_reports_only_the_final_bar():
    prices = alternating_prices(120)
    prices = prices[:60] + [p * 1.05 for p in prices[60:]]  # old shock at bar 60
    assert detect_last_bar("BTCUSDT", prices) == []
    prices.append(prices[-1] * 0.95)  # new shock on the last bar
    detections = detect_last_bar("BTCUSDT", prices)
    assert [d.kind for d in detections] == [RETURN_SHOCK]
    assert detections[0].score < -HOURLY_BAR_CONFIG.return_z


def test_run_anomaly_detection_adds_statistical_alarms_to_the_fixed_rules():
    calm = alternating_prices(120)
    volumes = [100.0] * 120
    quiet = run_anomaly_detection("ETHUSDT", calm, volumes)
    assert not [a for a in quiet if a.anomaly_type in STATISTICAL_DESCRIPTIONS]

    # A 2% bar: below the fixed 5% spike rule, far outside a 0.1% regime.
    shocked = calm + [calm[-1] * 1.02]
    anomalies = run_anomaly_detection("ETHUSDT", shocked, volumes + [100.0])
    statistical = [a for a in anomalies if a.anomaly_type in STATISTICAL_DESCRIPTIONS]
    assert [a.anomaly_type for a in statistical] == [RETURN_SHOCK]
    assert "price_spike" not in {a.anomaly_type for a in anomalies}
    info = statistical[0].to_dict()
    assert info["symbol"] == "ETHUSDT"
    assert info["severity"] == "critical"
    assert "standard deviations" in info["description"]
    assert info["timestamp"].endswith("+00:00")
