import itertools
import json
import math

import numpy as np
import pytest

import run_backtest
from baselines import DriftForecaster, NaiveForecaster, RidgeForecaster
from dataset import DATASET_PATH, Candles, build_supervised, load_candles
from walk_forward import (
    PriceForecasts,
    diebold_mariano,
    error_metrics,
    make_folds,
    run_walk_forward,
    to_prices,
)


def test_folds_cover_the_test_region_with_expanding_training():
    folds = make_folds(975, test_size=336, fold_size=48)
    assert len(folds) == 7
    assert folds[0].test_start == 975 - 336 and folds[-1].test_end == 975
    for prev, nxt in itertools.pairwise(folds):
        assert nxt.test_start == prev.test_end
        assert nxt.train_end > prev.train_end
    for f in folds:
        assert f.train_end == f.test_start


def test_partial_last_fold_and_too_little_history():
    folds = make_folds(100, test_size=30, fold_size=20)
    assert [(f.test_start, f.test_end) for f in folds] == [(70, 90), (90, 100)]
    with pytest.raises(ValueError):
        make_folds(100, test_size=80, fold_size=10)


def test_naive_metrics_match_an_independent_calculation():
    """Recompute naive MAE/RMSE straight from the raw JSON, not via the code."""
    rows = json.loads(DATASET_PATH.read_text())
    closes = [r["close"] for r in rows]
    window, test_size = 24, 336
    # Last test target is the final close; naive predicts the close before it.
    targets = closes[-test_size:]
    previous = closes[-test_size - 1 : -1]
    errors = [p - a for p, a in zip(previous, targets)]
    mae = math.fsum(abs(e) for e in errors) / test_size
    rmse = math.sqrt(math.fsum(e * e for e in errors) / test_size)

    candles = load_candles()
    data = build_supervised(candles, window)
    folds = make_folds(len(data), test_size=test_size, fold_size=48)
    result = run_walk_forward(data, NaiveForecaster, folds)
    metrics = error_metrics(to_prices(candles, data, folds, result.predictions))
    assert metrics["n"] == test_size
    assert metrics["mae"] == pytest.approx(mae, rel=1e-12)
    assert metrics["rmse"] == pytest.approx(rmse, rel=1e-12)
    assert metrics["directional_accuracy"] is None


def _mutate_after(candles: Candles, index: int, factor: float) -> Candles:
    def bump(a, f=factor):
        a = a.copy()
        a[index:] *= f
        return a

    return Candles(
        candles.timestamps_ms,
        bump(candles.open),
        bump(candles.high),
        bump(candles.low),
        bump(candles.close),
        bump(candles.volume, 3.0),
    )


@pytest.mark.parametrize("factory", [DriftForecaster, RidgeForecaster])
def test_no_look_ahead_future_mutation_leaves_past_forecasts_unchanged(factory):
    candles = load_candles()
    data = build_supervised(candles, 24)
    folds = make_folds(len(data), test_size=144, fold_size=48)
    k = 1
    first = folds[k].test_start
    origin = int(data.origins[first])
    # Everything up to candle origin + 1 is observed when that forecast is made.
    changed = _mutate_after(candles, origin + 2, 1.37)
    base = run_walk_forward(data, factory, folds).predictions
    mutated = run_walk_forward(
        build_supervised(changed, 24), factory, folds
    ).predictions
    offset = folds[0].test_start
    unchanged = first - offset + 1
    np.testing.assert_array_equal(base[:unchanged], mutated[:unchanged])
    # Control: the mutation is visible to later forecasts.
    if factory is RidgeForecaster:
        assert not np.array_equal(base[unchanged:], mutated[unchanged:])
        # Tightness: candle origin + 1 is inside the first forecast's window.
        boundary = run_walk_forward(
            build_supervised(_mutate_after(candles, origin + 1, 1.37), 24),
            factory,
            folds,
        ).predictions
        np.testing.assert_array_equal(base[: unchanged - 1], boundary[: unchanged - 1])
        assert base[unchanged - 1] != boundary[unchanged - 1]


def test_ridge_recovers_a_linear_signal_and_drift_learns_the_mean():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(600, 6, 2))
    y = 0.8 * X[:, -1, 0] - 0.3 * X[:, -2, 1] + 0.1 * rng.normal(size=600)
    ridge = RidgeForecaster()
    ridge.fit(X[:500], y[:500])
    rmse = np.sqrt(np.mean((ridge.predict(X[500:]) - y[500:]) ** 2))
    assert rmse < 0.15
    drift = DriftForecaster()
    drift.fit(X, y + 5.0)
    assert drift.predict(X[:3]) == pytest.approx([np.mean(y) + 5.0] * 3)


def test_error_metrics_and_direction():
    f = PriceForecasts(
        origin_close=np.array([100.0, 100.0, 100.0, 100.0]),
        actual=np.array([110.0, 90.0, 100.0, 105.0]),
        predicted=np.array([105.0, 95.0, 101.0, 100.0]),
    )
    m = error_metrics(f)
    assert m["mae"] == pytest.approx((5 + 5 + 1 + 5) / 4)
    assert m["rmse"] == pytest.approx(math.sqrt((25 + 25 + 1 + 25) / 4))
    # Row 3 has no actual move, row 4 no predicted move: two calls, both right.
    assert m["direction_calls"] == 2
    assert m["directional_accuracy"] == 1.0


def test_diebold_mariano():
    rng = np.random.default_rng(1)
    ref = rng.normal(scale=2.0, size=400)
    better = ref * 0.5
    dm = diebold_mariano(better, ref)
    assert dm["statistic"] < -5 and dm["p_value"] < 1e-6
    assert diebold_mariano(ref, ref) is None
    # Same losses in a different order: zero mean differential.
    reordered = diebold_mariano(np.roll(ref, 1), ref)
    assert abs(reordered["statistic"]) < 1e-9 and reordered["p_value"] > 0.999


def test_baseline_only_report_and_gate(tmp_path):
    code = run_backtest.main(["--no-lstm", "--gate", "--out-dir", str(tmp_path)])
    assert code == 0
    report = json.loads((tmp_path / "backtest-report.json").read_text())
    names = [row["model"] for row in report["metrics"]]
    assert names == ["naive_last_close", "drift", "ridge_window"]
    assert report["gate"]["passed"] is True
    assert len(report["design"]["folds"]) == 7
    lines = (tmp_path / "predictions.csv").read_text().strip().splitlines()
    assert len(lines) == 1 + 336
    assert lines[-1].startswith("2026-01-12T01:00:00+00:00")


def test_gate_flags_a_broken_model():
    args = run_backtest.parse_args(["--no-lstm"])
    report = {
        "metrics": [
            {
                "model": "lstm_seed0",
                "mae": 900.0,
                "rmse": 1000.0,
                "mape_pct": 1.0,
                "mean_error": float("nan"),
                "n": 335,
                "mae_ratio_vs_naive": 4.6,
            }
        ]
    }
    problems = run_backtest.gate(report, args)
    assert len(problems) == 3
