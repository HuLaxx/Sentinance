"""PyTorch LSTM next-hour return forecaster for the walk-forward backtest.

Training, per fold:

1. Standardise inputs and targets with statistics from the fitting part only.
2. Train on the oldest 85% of the fold's training windows, with early stopping
   on the newest 15% (a chronological validation tail, never shuffled across
   time). This chooses the number of epochs.
3. Re-initialise with the same seed and train on all training windows for the
   chosen number of epochs, so the most recent hours are not thrown away.

Fixed seeds, a single CPU thread and ``torch.use_deterministic_algorithms``
make a run bit-for-bit repeatable on the same machine and library versions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from baselines import chronological_split


@dataclass(frozen=True)
class LSTMConfig:
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 60
    patience: int = 8
    val_fraction: float = 0.15
    grad_clip: float = 1.0
    refit_full: bool = True
    seed: int = 0


def configure_determinism(threads: int = 1) -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)


class LSTMNet(nn.Module):
    def __init__(self, n_features: int, config: LSTMConfig) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(config.hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class LSTMForecaster:
    name = "lstm"

    def __init__(self, config: LSTMConfig | None = None) -> None:
        self.config = config or LSTMConfig()
        self.fit_info: dict = {}
        self.net: LSTMNet | None = None

    # ----------------------------------------------------------- scaling
    def _set_scaling(self, X: np.ndarray, y: np.ndarray) -> None:
        flat = X.reshape(-1, X.shape[2])
        self.x_mean = flat.mean(axis=0)
        self.x_std = np.maximum(flat.std(axis=0), 1e-8)
        self.y_mean = float(np.mean(y))
        self.y_std = max(float(np.std(y)), 1e-12)

    def _x(self, X: np.ndarray) -> torch.Tensor:
        return torch.as_tensor((X - self.x_mean) / self.x_std, dtype=torch.float32)

    def _y(self, y: np.ndarray) -> torch.Tensor:
        return torch.as_tensor((y - self.y_mean) / self.y_std, dtype=torch.float32)

    # ---------------------------------------------------------- training
    def _train(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        epochs: int,
        x_val: torch.Tensor | None = None,
        y_val: torch.Tensor | None = None,
    ) -> tuple[LSTMNet, int, float, int]:
        cfg = self.config
        torch.manual_seed(cfg.seed)
        generator = torch.Generator().manual_seed(cfg.seed)
        net = LSTMNet(x.shape[2], cfg)
        optimiser = torch.optim.AdamW(
            net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        loss_fn = nn.MSELoss()
        best_val, best_epoch, stale, epoch = math.inf, 0, 0, 0
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        n = x.shape[0]
        for epoch in range(1, epochs + 1):
            net.train()
            order = torch.randperm(n, generator=generator)
            for start in range(0, n, cfg.batch_size):
                idx = order[start : start + cfg.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(net(x[idx]), y[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
                optimiser.step()
            if x_val is None:
                continue
            net.eval()
            with torch.no_grad():
                val = float(loss_fn(net(x_val), y_val))
            if val < best_val - 1e-6:
                best_val, best_epoch, stale = val, epoch, 0
                best_state = {
                    k: v.detach().clone() for k, v in net.state_dict().items()
                }
            else:
                stale += 1
                if stale >= cfg.patience:
                    break
        if x_val is not None:
            net.load_state_dict(best_state)
        else:
            best_epoch = epochs
        net.eval()
        return net, best_epoch, best_val, epoch

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        cfg = self.config
        split = chronological_split(len(y), cfg.val_fraction)
        self._set_scaling(X[:split], y[:split])
        net, best_epoch, best_val, epochs_run = self._train(
            self._x(X[:split]),
            self._y(y[:split]),
            cfg.max_epochs,
            self._x(X[split:]),
            self._y(y[split:]),
        )
        self.fit_info = {
            "best_epoch": best_epoch,
            "epochs_run": epochs_run,
            "val_mse_standardised": round(best_val, 6),
            "early_stopping_train": split,
            "early_stopping_val": len(y) - split,
            "refit_full": cfg.refit_full,
        }
        if cfg.refit_full:
            self._set_scaling(X, y)
            net, _, _, _ = self._train(self._x(X), self._y(y), max(best_epoch, 1))
        self.net = net

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("fit() must be called before predict()")
        with torch.no_grad():
            out = self.net(self._x(X)).numpy().astype(float)
        return out * self.y_std + self.y_mean

    def describe(self) -> dict:
        return {"model": "torch.nn.LSTM + linear head", **asdict(self.config)}
