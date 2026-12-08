"""Reference forecasters for the walk-forward backtest (NumPy only).

Every forecaster predicts the next one-hour log return. ``fit`` sees only the
training windows of the current fold, and ``predict`` sees only test windows,
each of which contains data observed up to its own forecast origin.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Forecaster(Protocol):
    name: str

    def fit(self, X: np.ndarray, y: np.ndarray) -> None: ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


class NaiveForecaster:
    """Random walk: next close equals the last observed close (zero return)."""

    name = "naive_last_close"

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        return None

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(X.shape[0])


class DriftForecaster:
    """Random walk with drift: the mean training return."""

    name = "drift"

    def __init__(self) -> None:
        self.mu = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.mu = float(np.mean(y))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.mu)


def chronological_split(n: int, val_fraction: float) -> int:
    """Index where the validation tail starts (at least one sample each side)."""
    if n < 2:
        raise ValueError("Need at least two training samples")
    n_val = max(1, round(n * val_fraction))
    return max(1, n - n_val)


class RidgeForecaster:
    """Linear autoregression on the same flattened windows the LSTM receives.

    Inputs are standardised with training statistics only. The ridge penalty
    is chosen on a chronological validation tail of the training data, then
    the model is refitted on the whole training window.
    """

    name = "ridge_window"

    def __init__(
        self,
        alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5),
        val_fraction: float = 0.15,
    ) -> None:
        self.alphas = alphas
        self.val_fraction = val_fraction
        self.alpha: float | None = None

    @staticmethod
    def _solve(Z: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
        y_mean = float(np.mean(y))
        gram = Z.T @ Z + alpha * np.eye(Z.shape[1])
        coef = np.linalg.solve(gram, Z.T @ (y - y_mean))
        return coef, y_mean

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        return (X.reshape(X.shape[0], -1) - self.mean) / self.scale

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        flat = X.reshape(X.shape[0], -1)
        split = chronological_split(len(y), self.val_fraction)
        best: tuple[float, float] | None = None
        for alpha in self.alphas:
            self.mean = flat[:split].mean(axis=0)
            self.scale = np.maximum(flat[:split].std(axis=0), 1e-12)
            coef, intercept = self._solve(
                self._standardise(X[:split]), y[:split], alpha
            )
            pred = self._standardise(X[split:]) @ coef + intercept
            mse = float(np.mean((pred - y[split:]) ** 2))
            # Ties prefer the larger penalty (iteration order is ascending).
            if best is None or mse <= best[0]:
                best = (mse, alpha)
        assert best is not None
        self.alpha = best[1]
        self.mean = flat.mean(axis=0)
        self.scale = np.maximum(flat.std(axis=0), 1e-12)
        self.coef, self.intercept = self._solve(self._standardise(X), y, self.alpha)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._standardise(X) @ self.coef + self.intercept
