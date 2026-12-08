"""LSTM tests. They need PyTorch.

Locally they skip when torch is missing. CI sets ``REQUIRE_TORCH=1`` so a
missing torch fails the job instead of silently skipping.
"""

import json
import math
import os

import numpy as np
import pytest

if os.environ.get("REQUIRE_TORCH") == "1":
    import torch  # noqa: F401
else:
    pytest.importorskip("torch")

import run_backtest
from baselines import RidgeForecaster
from dataset import build_supervised, load_candles
from lstm_forecaster import (
    LSTMConfig,
    LSTMForecaster,
    configure_determinism,
)
from walk_forward import make_folds, run_walk_forward

configure_determinism(threads=1)


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _ar1_windows(n=1200, window=24, phi=0.7, seed=3):
    rng = np.random.default_rng(seed)
    r = np.zeros(n + window + 1)
    for t in range(1, r.size):
        r[t] = phi * r[t - 1] + rng.normal()
    X = np.stack([r[i : i + window] for i in range(n)])[:, :, None]
    y = r[window : window + n]
    return X, y


def test_same_seed_is_bit_for_bit_repeatable_and_seed_matters():
    X, y = _ar1_windows(n=300)
    cfg = LSTMConfig(max_epochs=4, hidden_size=8, seed=11)
    a, b = LSTMForecaster(cfg), LSTMForecaster(cfg)
    a.fit(X[:250], y[:250])
    b.fit(X[:250], y[:250])
    np.testing.assert_array_equal(a.predict(X[250:]), b.predict(X[250:]))
    c = LSTMForecaster(LSTMConfig(max_epochs=4, hidden_size=8, seed=12))
    c.fit(X[:250], y[:250])
    assert not np.array_equal(a.predict(X[250:]), c.predict(X[250:]))


def test_learns_autoregressive_signal_beyond_the_naive_forecast():
    """AR(1) with phi=0.7: the best possible RMSE ratio vs zero is ~0.71."""
    X, y = _ar1_windows()
    model = LSTMForecaster(LSTMConfig(max_epochs=80, patience=10, seed=0))
    model.fit(X[:1000], y[:1000])
    ratio = _rmse(model.predict(X[1000:]), y[1000:]) / _rmse(0.0, y[1000:])
    assert ratio < 0.85, ratio
    assert model.fit_info["best_epoch"] >= 1


def test_learns_a_nonlinear_signal_a_linear_model_cannot():
    """y = |x_last| - E|x| has zero linear correlation with any input."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(1600, 8, 1))
    y = np.abs(X[:, -1, 0]) - math.sqrt(2 / math.pi) + 0.2 * rng.normal(size=1600)
    ridge = RidgeForecaster()
    ridge.fit(X[:1300], y[:1300])
    ridge_rmse = _rmse(ridge.predict(X[1300:]), y[1300:])
    lstm = LSTMForecaster(
        LSTMConfig(max_epochs=200, patience=20, learning_rate=3e-3, seed=0)
    )
    lstm.fit(X[:1300], y[:1300])
    lstm_rmse = _rmse(lstm.predict(X[1300:]), y[1300:])
    assert lstm_rmse < 0.8 * ridge_rmse, (lstm_rmse, ridge_rmse)


def test_lstm_walk_forward_has_no_look_ahead():
    candles = load_candles()
    data = build_supervised(candles, 24)
    folds = make_folds(len(data), test_size=96, fold_size=48)
    cfg = LSTMConfig(max_epochs=3, hidden_size=8, seed=0)
    first = folds[1].test_start
    origin = int(data.origins[first])
    close = candles.close.copy()
    close[origin + 2 :] *= 1.25
    high = np.maximum(candles.high, close)
    mutated = type(candles)(
        candles.timestamps_ms, candles.open, high, candles.low, close, candles.volume
    )
    base = run_walk_forward(data, lambda: LSTMForecaster(cfg), folds).predictions
    other = run_walk_forward(
        build_supervised(mutated, 24), lambda: LSTMForecaster(cfg), folds
    ).predictions
    keep = first - folds[0].test_start + 1
    np.testing.assert_array_equal(base[:keep], other[:keep])
    assert not np.array_equal(base[keep:], other[keep:])


def test_predict_before_fit_fails():
    with pytest.raises(RuntimeError):
        LSTMForecaster().predict(np.zeros((1, 3, 1)))


def test_end_to_end_report_with_lstm(tmp_path):
    code = run_backtest.main(
        [
            "--seeds",
            "0",
            "1",
            "--max-epochs",
            "3",
            "--hidden-size",
            "8",
            "--gate",
            "--max-mae-ratio",
            "3.0",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    report = json.loads((tmp_path / "backtest-report.json").read_text())
    names = [row["model"] for row in report["metrics"]]
    assert names[-3:] == ["lstm_seed0", "lstm_seed1", "lstm_seed_ensemble"]
    assert report["lstm"]["torch"]
    assert set(report["lstm_seed_summary"]) >= {"mae", "rmse"}
    for row in report["fit_details"]["lstm_seed0"]:
        assert 1 <= row["best_epoch"] <= 3
