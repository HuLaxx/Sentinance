"""Walk-forward backtest: PyTorch LSTM vs naive, drift and ridge baselines.

Usage (from ``apps/ml/backtest``)::

    python run_backtest.py --seeds 0 1 2 --out-dir report --gate

Writes ``backtest-report.json``, ``backtest-report.md`` and
``predictions.csv``. With ``--gate`` the exit code is non-zero when a metric is
non-finite, the forecast count does not reconcile, or any LSTM seed has an MAE
above ``--max-mae-ratio`` times the naive MAE (a guard against a broken
training loop, not a claim that the LSTM beats the baseline).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from baselines import DriftForecaster, NaiveForecaster, RidgeForecaster
from dataset import (
    DATASET_PATH,
    DATASET_SHA256,
    HOUR_MS,
    build_supervised,
    describe,
    load_candles,
    utc_iso,
)
from walk_forward import (
    diebold_mariano,
    error_metrics,
    make_folds,
    run_walk_forward,
    to_prices,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, default=DATASET_PATH)
    p.add_argument("--sha256", default=DATASET_SHA256)
    p.add_argument("--window", type=int, default=24, help="hours of history")
    p.add_argument("--test-size", type=int, default=336, help="hours (14 days)")
    p.add_argument("--fold-size", type=int, default=48, help="refit every N hours")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--max-epochs", type=int, default=60)
    p.add_argument("--hidden-size", type=int, default=32)
    p.add_argument("--no-lstm", action="store_true", help="baselines only")
    p.add_argument("--max-mae-ratio", type=float, default=1.5)
    p.add_argument("--gate", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("backtest-report"))
    return p.parse_args(argv)


def _row(name: str, metrics: dict, naive: dict, dm: dict | None) -> dict:
    return {
        "model": name,
        **metrics,
        "rmse_skill_vs_naive": 1.0 - metrics["rmse"] / naive["rmse"],
        "mae_ratio_vs_naive": metrics["mae"] / naive["mae"],
        "dm_vs_naive": dm,
    }


def run(args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    candles = load_candles(args.dataset, args.sha256)
    data = build_supervised(candles, args.window)
    folds = make_folds(len(data), test_size=args.test_size, fold_size=args.fold_size)
    test_slice = slice(folds[0].test_start, folds[-1].test_end)
    target_close_ms = candles.timestamps_ms[data.origins[test_slice] + 2] + HOUR_MS

    factories = {
        "naive_last_close": NaiveForecaster,
        "drift": DriftForecaster,
        "ridge_window": RidgeForecaster,
    }
    results = {name: run_walk_forward(data, f, folds) for name, f in factories.items()}

    lstm_meta = None
    if not args.no_lstm:
        import torch

        from lstm_forecaster import LSTMConfig, LSTMForecaster, configure_determinism

        configure_determinism(threads=1)
        for seed in args.seeds:
            cfg = LSTMConfig(
                seed=seed, max_epochs=args.max_epochs, hidden_size=args.hidden_size
            )
            results[f"lstm_seed{seed}"] = run_walk_forward(
                data, lambda cfg=cfg: LSTMForecaster(cfg), folds
            )
        lstm_meta = {
            **LSTMForecaster(LSTMConfig()).describe(),
            "torch": torch.__version__,
        }
        lstm_meta.update(
            {"max_epochs": args.max_epochs, "hidden_size": args.hidden_size}
        )

    prices = {
        n: to_prices(candles, data, folds, r.predictions) for n, r in results.items()
    }
    if not args.no_lstm:
        ensemble = np.mean(
            [results[f"lstm_seed{s}"].predictions for s in args.seeds], axis=0
        )
        prices["lstm_seed_ensemble"] = to_prices(candles, data, folds, ensemble)

    naive_prices = prices["naive_last_close"]
    naive_errors = naive_prices.predicted - naive_prices.actual
    naive_metrics = error_metrics(naive_prices)
    table = []
    for name, f in prices.items():
        m = error_metrics(f)
        dm = (
            None
            if name == "naive_last_close"
            else diebold_mariano(f.predicted - f.actual, naive_errors)
        )
        table.append(_row(name, m, naive_metrics, dm))

    lstm_rows = [
        r
        for r in table
        if r["model"].startswith("lstm_seed") and "ensemble" not in r["model"]
    ]
    seed_summary = None
    if lstm_rows:
        seed_summary = {
            key: {
                "mean": float(np.mean([r[key] for r in lstm_rows])),
                "std": float(np.std([r[key] for r in lstm_rows])),
            }
            for key in ("mae", "rmse", "rmse_skill_vs_naive", "directional_accuracy")
        }

    report = {
        "report": "sentinance_lstm_walk_forward_v1",
        "dataset": describe(candles, args.dataset),
        "task": "one-step-ahead next-hour close (via predicted log return)",
        "design": {
            "window_hours": args.window,
            "features": ["log_return", "log_high_low_range", "log1p_volume"],
            "test_hours": args.test_size,
            "refit_every_hours": args.fold_size,
            "scheme": "expanding window; fresh model per fold; no test data in fit",
            "folds": [
                {
                    "fold": f.index,
                    "train_samples": f.train_end,
                    "first_target_close_utc": utc_iso(
                        int(target_close_ms[f.test_start - folds[0].test_start])
                    ),
                    "last_target_close_utc": utc_iso(
                        int(target_close_ms[f.test_end - 1 - folds[0].test_start])
                    ),
                }
                for f in folds
            ],
            "supervised_samples": len(data),
        },
        "lstm": lstm_meta,
        "metrics": table,
        "lstm_seed_summary": seed_summary,
        "fit_details": {n: r.fold_info for n, r in results.items()},
        "fit_seconds": {n: round(r.fit_seconds, 3) for n, r in results.items()},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "wall_seconds": None,
        "limitations": (
            "One fixed 1,000-hour BTCUSDT sample and a 14-day test window. Results "
            "describe this sample only: not live performance, not trading "
            "profitability, and not evidence that the LSTM generalises."
        ),
    }
    report["wall_seconds"] = round(time.perf_counter() - started, 2)
    report["_prices"] = prices
    report["_target_close_ms"] = target_close_ms
    return report


def gate(report: dict, args: argparse.Namespace) -> list[str]:
    problems = []
    for row in report["metrics"]:
        for key in ("mae", "rmse", "mape_pct", "mean_error"):
            if not math.isfinite(row[key]):
                problems.append(f"{row['model']}: non-finite {key}")
        if row["n"] != args.test_size:
            problems.append(
                f"{row['model']}: {row['n']} forecasts, expected {args.test_size}"
            )
        if (
            row["model"].startswith("lstm")
            and row["mae_ratio_vs_naive"] > args.max_mae_ratio
        ):
            problems.append(
                f"{row['model']}: MAE {row['mae']:.2f} is more than "
                f"{args.max_mae_ratio}x naive (ratio {row['mae_ratio_vs_naive']:.3f})"
            )
    return problems


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}"


def markdown(report: dict) -> str:
    ds, design = report["dataset"], report["design"]
    lines = [
        "| Model | MAE (USD) | RMSE (USD) | MAPE % | RMSE skill vs naive | Direction acc. | DM stat vs naive (p) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["metrics"]:
        dm = r["dm_vs_naive"]
        dm_text = "—" if dm is None else f"{dm['statistic']:+.2f} ({dm['p_value']:.3f})"
        acc = r["directional_accuracy"]
        calls = r["direction_calls"]
        acc_text = "n/a" if acc is None else f"{acc:.3f} ({calls})"
        lines.append(
            f"| `{r['model']}` | {_fmt(r['mae'])} | {_fmt(r['rmse'])} | "
            f"{_fmt(r['mape_pct'], 3)} | {r['rmse_skill_vs_naive']:+.4f} | "
            f"{acc_text} | {dm_text} |"
        )
    head = [
        (
            f"**Data:** {ds['symbol']} {ds['interval']}, {ds['candles']} candles "
            f"{ds['first_open_utc']} → {ds['last_open_utc']} (sha256 `{ds['sha256'][:12]}…`). "
            f"**Test:** last {design['test_hours']} hourly forecasts, refit every "
            f"{design['refit_every_hours']} h ({len(design['folds'])} folds), "
            f"window {design['window_hours']} h. **Wall time:** {report['wall_seconds']} s."
        ),
        "",
    ]
    summary = report.get("lstm_seed_summary")
    tail = []
    if summary:
        tail = [
            "",
            (
                f"LSTM across seeds: MAE {summary['mae']['mean']:.2f} ± {summary['mae']['std']:.2f}, "
                f"RMSE {summary['rmse']['mean']:.2f} ± {summary['rmse']['std']:.2f}, "
                f"RMSE skill {summary['rmse_skill_vs_naive']['mean']:+.4f} ± "
                f"{summary['rmse_skill_vs_naive']['std']:.4f}."
            ),
        ]
    tail += ["", *fit_summary(report)]
    tail += [
        "",
        (
            "Negative DM statistic = lower squared error than naive. Two-sided "
            "Diebold-Mariano, HLN-corrected, normal approximation."
        ),
    ]
    return "\n".join(head + lines + tail) + "\n"


def fit_summary(report: dict) -> list[str]:
    """One line per fitted model: what each fold chose and how long it took."""
    out = []
    for name, folds in report["fit_details"].items():
        seconds = report["fit_seconds"][name]
        if folds and "ridge_alpha" in folds[0]:
            alphas = ", ".join(f"{f['ridge_alpha']:g}" for f in folds)
            out.append(f"- `{name}`: alpha per fold [{alphas}]; fit {seconds} s")
        elif folds and "best_epoch" in folds[0]:
            epochs = ", ".join(str(f["best_epoch"]) for f in folds)
            out.append(
                f"- `{name}`: early-stopping epoch per fold [{epochs}]; fit {seconds} s"
            )
    return out


def write_outputs(report: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prices = report.pop("_prices")
    target_ms = report.pop("_target_close_ms")
    (out_dir / "backtest-report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (out_dir / "backtest-report.md").write_text(markdown(report))
    names = list(prices)
    with (out_dir / "predictions.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["target_close_utc", "origin_close", "actual", *names])
        first = prices[names[0]]
        for i in range(first.actual.shape[0]):
            writer.writerow(
                [
                    utc_iso(int(target_ms[i])),
                    f"{first.origin_close[i]:.2f}",
                    f"{first.actual[i]:.2f}",
                    *(f"{prices[n].predicted[i]:.4f}" for n in names),
                ]
            )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run(args)
    problems = gate(report, args)
    report["gate"] = {
        "enabled": args.gate,
        "max_lstm_mae_ratio_vs_naive": args.max_mae_ratio,
        "problems": problems,
        "passed": not problems,
    }
    write_outputs(report, args.out_dir)
    print((args.out_dir / "backtest-report.md").read_text())
    if problems:
        print("Gate problems:", *problems, sep="\n  ", file=sys.stderr)
    return 1 if (args.gate and problems) else 0


if __name__ == "__main__":
    raise SystemExit(main())
