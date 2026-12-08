"""Expanding-window walk-forward evaluation with price-space metrics."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from baselines import Forecaster
from dataset import Candles, SupervisedSet


@dataclass(frozen=True)
class Fold:
    index: int
    train_end: int  # training samples are [0, train_end)
    test_start: int
    test_end: int  # test samples are [test_start, test_end)


@dataclass
class WalkForwardResult:
    name: str
    predictions: np.ndarray  # predicted log returns for every test sample
    fold_info: list[dict] = field(default_factory=list)
    fit_seconds: float = 0.0


def make_folds(
    n_samples: int, *, test_size: int, fold_size: int, min_train: int = 50
) -> list[Fold]:
    """Test on the last ``test_size`` samples, refitting every ``fold_size``.

    Each fold trains on every sample before its first test sample. The last
    training target is the return that ends exactly at the first test origin,
    so it is already observed when that forecast is made: no gap is needed for
    one-step-ahead forecasts.
    """
    if fold_size < 1 or test_size < 1:
        raise ValueError("fold_size and test_size must be positive")
    test_start = n_samples - test_size
    if test_start < min_train:
        raise ValueError(
            f"Only {test_start} training samples before the test region; "
            f"need at least {min_train}"
        )
    folds = []
    for k, start in enumerate(range(test_start, n_samples, fold_size)):
        folds.append(Fold(k, start, start, min(start + fold_size, n_samples)))
    return folds


def run_walk_forward(
    data: SupervisedSet,
    factory: Callable[[], Forecaster],
    folds: list[Fold],
) -> WalkForwardResult:
    """Fit a fresh model per fold on the past and predict that fold."""
    chunks = []
    info = []
    name = ""
    total = 0.0
    for fold in folds:
        model = factory()
        name = model.name
        started = time.perf_counter()
        model.fit(data.X[: fold.train_end], data.y[: fold.train_end])
        elapsed = time.perf_counter() - started
        total += elapsed
        pred = np.asarray(
            model.predict(data.X[fold.test_start : fold.test_end]), dtype=float
        )
        if pred.shape != (fold.test_end - fold.test_start,):
            raise ValueError(f"{name} returned shape {pred.shape} for fold {fold}")
        if not np.all(np.isfinite(pred)):
            raise ValueError(f"{name} produced non-finite predictions in fold {fold}")
        chunks.append(pred)
        entry = {
            "fold": fold.index,
            "train_samples": fold.train_end,
            "test_samples": fold.test_end - fold.test_start,
            "fit_seconds": round(elapsed, 4),
        }
        entry.update(getattr(model, "fit_info", {}) or {})
        if getattr(model, "alpha", None) is not None:
            entry["ridge_alpha"] = model.alpha
        info.append(entry)
    return WalkForwardResult(name, np.concatenate(chunks), info, total)


@dataclass(frozen=True)
class PriceForecasts:
    origin_close: np.ndarray
    actual: np.ndarray
    predicted: np.ndarray


def to_prices(
    candles: Candles, data: SupervisedSet, folds: list[Fold], pred_returns: np.ndarray
) -> PriceForecasts:
    """Convert predicted log returns into next-hour close forecasts."""
    origins = data.origins[folds[0].test_start : folds[-1].test_end]
    origin_close = candles.close[origins + 1]
    actual = candles.close[origins + 2]
    return PriceForecasts(origin_close, actual, origin_close * np.exp(pred_returns))


def error_metrics(f: PriceForecasts) -> dict:
    err = f.predicted - f.actual
    n = int(err.shape[0])
    pred_move = np.sign(f.predicted - f.origin_close)
    true_move = np.sign(f.actual - f.origin_close)
    called = (pred_move != 0) & (true_move != 0)
    return {
        "n": n,
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(np.mean(err**2))),
        "mape_pct": float(100 * np.mean(np.abs(err) / f.actual)),
        "mean_error": float(np.mean(err)),
        "directional_accuracy": (
            float(np.mean(pred_move[called] == true_move[called]))
            if np.any(called)
            else None
        ),
        "direction_calls": int(np.count_nonzero(called)),
    }


def diebold_mariano(
    model_errors: np.ndarray, reference_errors: np.ndarray
) -> dict | None:
    """Two-sided Diebold-Mariano test on squared loss, horizon 1.

    Uses the Harvey-Leybourne-Newbold small-sample factor and a normal
    approximation for the p-value. A negative statistic means the model has
    lower squared error than the reference. Returns ``None`` when the loss
    differential is identically zero (for example a model compared with itself).
    """
    d = np.asarray(model_errors) ** 2 - np.asarray(reference_errors) ** 2
    n = d.shape[0]
    var = float(np.mean((d - d.mean()) ** 2))
    if n < 3 or var == 0.0:
        return None
    stat = float(d.mean() / math.sqrt(var / n) * math.sqrt((n - 1) / n))
    return {
        "statistic": stat,
        "p_value": float(math.erfc(abs(stat) / math.sqrt(2))),
        "n": int(n),
        "mean_squared_error_difference": float(d.mean()),
    }
