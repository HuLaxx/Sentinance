"""Drift statistics, drift monitor and Page-Hinkley performance monitor contracts."""

import math
import random

import pytest

from drift_monitor import (
    FEATURES,
    DriftMonitor,
    FeatureThresholds,
    PerformanceMonitor,
    _quantile,
    bar_features,
    kolmogorov_sf,
    ks_pvalue,
    ks_statistic,
    moving_block_bootstrap,
    psi,
    quantile_edges,
    textbook_thresholds,
    validate_bars,
)


def make_bars(n, *, sigma=0.005, volume=500.0, seed=0, start=1_700_000_000_000):
    rng = random.Random(seed)
    bars, close = [], 100.0
    for i in range(n):
        open_ = close
        close = open_ * math.exp(rng.gauss(0, sigma))
        spread = abs(rng.gauss(0, sigma))
        bars.append(
            {
                "timestamp": start + i * 3_600_000,
                "open": open_,
                "high": max(open_, close) * math.exp(spread),
                "low": min(open_, close) * math.exp(-spread),
                "close": close,
                "volume": volume * math.exp(rng.gauss(0, 0.3)),
            }
        )
    return bars


# -- bar validation and features ------------------------------------------


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("close", float("nan"), "non-finite"),
        ("low", -1.0, "non-positive"),
        ("volume", -5.0, "negative volume"),
        ("high", 1.0, "low <= open"),
        ("close", "abc", "numeric"),
    ],
)
def test_validate_bars_rejects_bad_values(field, value, message):
    bars = make_bars(5)
    bars[2][field] = value
    with pytest.raises(ValueError, match=message):
        validate_bars(bars)


def test_validate_bars_rejects_missing_fields_order_and_size():
    bars = make_bars(5)
    del bars[1]["volume"]
    with pytest.raises(ValueError, match="missing"):
        validate_bars(bars)
    bars = make_bars(5)
    bars[3]["timestamp"] = bars[2]["timestamp"]
    with pytest.raises(ValueError, match="increasing"):
        validate_bars(bars)
    with pytest.raises(ValueError, match="two bars"):
        validate_bars(make_bars(1))


def test_bar_features_are_aligned_and_exact():
    bars = make_bars(4)
    features = bar_features(bars)
    assert set(features) == set(FEATURES)
    assert all(len(values) == 3 for values in features.values())
    assert features["log_return"][0] == pytest.approx(
        math.log(bars[1]["close"] / bars[0]["close"])
    )
    assert features["abs_log_return"][1] == pytest.approx(
        abs(features["log_return"][1])
    )
    assert features["log_volume"][2] == pytest.approx(math.log1p(bars[3]["volume"]))
    assert features["log_range"][0] == pytest.approx(
        math.log(bars[1]["high"] / bars[1]["low"])
    )


# -- statistics -------------------------------------------------------------


def test_quantile_matches_numpy_linear_interpolation():
    np = pytest.importorskip("numpy")
    rng = random.Random(3)
    values = sorted(rng.gauss(0, 1) for _ in range(97))
    for q in (0.0, 0.1, 0.25, 0.5, 0.9, 0.995, 1.0):
        assert _quantile(values, q) == pytest.approx(float(np.quantile(values, q)))
    with pytest.raises(ValueError):
        _quantile([], 0.5)


def test_quantile_edges_collapse_ties_and_need_two_bins():
    assert quantile_edges([1.0] * 50, 10) == [1.0]
    assert quantile_edges(list(range(101)), 4) == [25.0, 50.0, 75.0]
    with pytest.raises(ValueError):
        quantile_edges([1.0, 2.0], 1)


def test_psi_is_near_zero_for_same_sample_and_grows_with_shift():
    rng = random.Random(4)
    reference = [rng.gauss(0, 1) for _ in range(2000)]
    assert psi(reference, reference) == pytest.approx(0.0, abs=1e-12)
    small = psi(reference, [x + 0.2 for x in reference])
    large = psi(reference, [x + 1.0 for x in reference])
    assert 0 < small < large
    assert large > 0.25
    # A constant reference (all ties) still scores without dividing by zero.
    assert psi([0.0] * 100, [0.0] * 50 + [1.0] * 50) > 1.0
    with pytest.raises(ValueError):
        psi([], [1.0])


def test_ks_statistic_and_pvalue_match_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    scipy_special = pytest.importorskip("scipy.special")
    rng = random.Random(5)
    for shift in (0.0, 0.2, 0.7):
        a = [rng.gauss(0, 1) for _ in range(400)]
        b = [rng.gauss(shift, 1) for _ in range(150)]
        expected = scipy_stats.ks_2samp(a, b)
        assert ks_statistic(a, b) == pytest.approx(expected.statistic, abs=1e-12)
    for x in (0.2, 0.5, 0.8, 1.0, 1.36, 1.63, 2.5):
        assert kolmogorov_sf(x) == pytest.approx(
            float(scipy_special.kolmogorov(x)), abs=1e-10
        )


def test_ks_statistic_handles_ties_and_extremes():
    assert ks_statistic([1.0, 1.0, 2.0], [1.0, 1.0, 2.0]) == 0.0
    assert ks_statistic([0.0, 0.0], [1.0, 1.0]) == 1.0
    assert ks_statistic([1.0, 2.0, 2.0, 3.0], [2.0]) == pytest.approx(0.25)
    assert kolmogorov_sf(0.0) == 1.0
    assert kolmogorov_sf(10.0) < 1e-80
    assert ks_pvalue(0.0, 100, 100) == 1.0
    with pytest.raises(ValueError):
        ks_statistic([], [1.0])


def test_moving_block_bootstrap_keeps_contiguous_blocks():
    rows = [(float(i),) for i in range(100)]
    sample = moving_block_bootstrap(rows, 50, 10, random.Random(0))
    assert len(sample) == 50
    for k in range(0, 50, 10):
        block = [row[0] for row in sample[k : k + 10]]
        assert block == [block[0] + j for j in range(10)]
    with pytest.raises(ValueError):
        moving_block_bootstrap(rows, 10, 0, random.Random(0))
    with pytest.raises(ValueError):
        moving_block_bootstrap(rows, 10, 101, random.Random(0))


# -- drift monitor ------------------------------------------------------------


def test_thresholds_validate():
    with pytest.raises(ValueError):
        FeatureThresholds(psi_warn=0.3, psi_drift=0.2, ks_warn=0.1, ks_drift=0.2)
    with pytest.raises(ValueError):
        FeatureThresholds(psi_warn=0.1, psi_drift=math.inf, ks_warn=0.1, ks_drift=0.2)
    textbook = textbook_thresholds(500, 168)
    assert textbook.psi_drift == 0.25
    # KS D cut-off that corresponds to an i.i.d. p-value of about 0.01.
    assert ks_pvalue(textbook.ks_drift, 500, 168) == pytest.approx(0.01, abs=1e-3)


def test_monitor_configuration_errors():
    bars = make_bars(300)
    with pytest.raises(ValueError, match="10 bars"):
        DriftMonitor(bars, window=5)
    with pytest.raises(ValueError, match="two windows"):
        DriftMonitor(bars, window=200)
    with pytest.raises(ValueError, match="missing"):
        DriftMonitor(
            bars, window=50, thresholds={"log_return": textbook_thresholds(299, 50)}
        )
    with pytest.raises(ValueError, match="quantile"):
        DriftMonitor.calibrate(bars, window=50, warn_quantile=0.99, drift_quantile=0.9)
    with pytest.raises(ValueError, match="resamples"):
        DriftMonitor.calibrate(bars, window=50, resamples=10)


def test_calibration_is_deterministic_and_ordered():
    bars = make_bars(400)
    first = DriftMonitor.calibrate(bars, window=72, resamples=100, seed=7)
    second = DriftMonitor.calibrate(bars, window=72, resamples=100, seed=7)
    other = DriftMonitor.calibrate(bars, window=72, resamples=100, seed=8)
    assert first.thresholds_dict() == second.thresholds_dict()
    assert first.thresholds_dict() != other.thresholds_dict()
    for limits in first.thresholds.values():
        assert limits.psi_warn <= limits.psi_drift
        assert limits.ks_warn <= limits.ks_drift


def test_calibrated_monitor_separates_same_regime_from_shifted_windows():
    reference = make_bars(500, seed=1)
    monitor = DriftMonitor.calibrate(reference, window=100, resamples=200, seed=0)
    same = make_bars(101, seed=2, start=reference[-1]["timestamp"] + 3_600_000)
    assert monitor.assess(same).status != "drift"
    calm_to_wild = make_bars(101, seed=3, sigma=0.015, start=same[-1]["timestamp"] + 1)
    report = monitor.assess(calm_to_wild)
    assert report.status == "drift"
    assert {"abs_log_return", "log_range"} <= set(report.drifted_features)
    busy = make_bars(101, seed=4, volume=2000.0)
    assert monitor.assess(busy).drifted_features == ["log_volume"]
    payload = report.to_dict()
    assert payload["window_bars"] == 100 and len(payload["features"]) == len(FEATURES)


def test_assess_features_rejects_mismatched_input():
    monitor = DriftMonitor(make_bars(300), window=50)
    with pytest.raises(ValueError, match="match"):
        monitor.assess_features({"log_return": [0.0] * 50})
    uneven = {name: [0.0] * 50 for name in FEATURES}
    uneven["log_volume"] = [0.0] * 49
    with pytest.raises(ValueError, match="lengths"):
        monitor.assess_features(uneven)
    with pytest.raises(ValueError, match="10 bars"):
        monitor.assess_features({name: [0.0] * 5 for name in FEATURES})
    bad = {name: [0.0] * 50 for name in FEATURES}
    bad["log_return"][3] = math.nan
    with pytest.raises(ValueError, match="finite"):
        monitor.assess_features(bad)


# -- performance monitor ------------------------------------------------------


def test_performance_monitor_stays_quiet_when_model_matches_naive():
    rng = random.Random(9)
    monitor = PerformanceMonitor()
    price = 100.0
    for _ in range(2000):
        previous, price = price, price * math.exp(rng.gauss(0, 0.005))
        noise = math.exp(rng.gauss(0, 0.0002))
        assert monitor.update(price, previous * noise, previous) is False
    status = monitor.status()
    assert status.status == "ok" and status.alarm_at is None
    assert status.observations == 2000
    assert abs(status.rolling_skill) < 0.1


def test_performance_monitor_alarms_once_after_degradation():
    rng = random.Random(10)
    monitor = PerformanceMonitor()
    price, raised = 100.0, []
    for step in range(400):
        previous, price = price, price * math.exp(rng.gauss(0, 0.005))
        model = previous * (1.02 if step >= 200 else 1.0)  # 4 sigma bias from bar 200
        if monitor.update(price, model, previous):
            raised.append(step)
    assert len(raised) == 1
    assert 200 <= raised[0] < 215
    status = monitor.status()
    assert status.status == "degraded"
    assert status.rolling_skill < 0


def test_performance_monitor_warmup_and_validation():
    monitor = PerformanceMonitor(warmup=3)
    for _ in range(3):
        assert monitor.update(100.0, 50.0, 100.0) is False
    assert monitor.scale is not None
    assert monitor.status().page_hinkley == 0.0
    with pytest.raises(ValueError):
        monitor.update(100.0, math.nan, 100.0)
    with pytest.raises(ValueError):
        monitor.update(-1.0, 100.0, 100.0)
    for kwargs in ({"threshold": 0}, {"delta": -1}, {"warmup": 0}, {"skill_window": 1}):
        with pytest.raises(ValueError):
            PerformanceMonitor(**kwargs)
    assert PerformanceMonitor().status().rolling_skill is None
