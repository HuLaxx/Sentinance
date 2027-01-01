# MLOps: drift monitoring, a gated model registry and rollback

**Status:** implemented and evaluated in CI on the pinned real hourly BTCUSDT
sample. The drift windows and serving faults are **semi-synthetic**: real bars
with known, injected shifts. Nothing is deployed, and no live traffic is
monitored.

This replaces the untested `apps/ml/drift_detection.py` and the unused MLflow
configuration in `apps/ml/mlflow_config.py` as the project's evidence for model
monitoring and model registry work. Neither of those files runs in any workflow.

## What it does

```
training/reference bars ──► DriftMonitor.calibrate (block bootstrap) ──► per-feature thresholds
latest week of bars ─────► DriftMonitor.assess ──► ok / warn / drift ──┐
                                                                       ▼
evaluation report ──► ModelRegistry.register ──► promote (gate) ──► production
                                                     ▲                   │
                               non-inferiority vs    │                   ▼
                               baseline + champion   │      PerformanceMonitor (Page-Hinkley)
                                                     │                   │ degraded
                                                     └──── rollback ◄────┘
```

| Part | File | What it does |
| --- | --- | --- |
| Drift statistics | [`apps/api/drift_monitor.py`](../apps/api/drift_monitor.py) | PSI on reference-quantile bins, two-sample KS statistic, Kolmogorov survival function, all in the standard library. Tests check them against NumPy and SciPy. |
| Drift monitor | same file, `DriftMonitor` | Four features per hourly bar: log return, absolute log return, log1p volume and log high/low range. Thresholds come from a moving-block bootstrap (24-bar blocks) of the reference, so the volatility clustering of real returns is kept. The textbook PSI 0.25 and KS p < 0.01 cut-offs are available for comparison. |
| Performance monitor | same file, `PerformanceMonitor` | A one-sided Page-Hinkley test on `(abs model error - abs naive error) / EWMA(abs naive error)`. It raises `degraded` once the served model is persistently worse than last-close. |
| Registry | [`apps/api/model_registry.py`](../apps/api/model_registry.py) | Versions are the SHA-256 of the canonical evaluation report, built on `experiment_registry`. Stages are candidate, production and archived. Promotion runs a gate and the previous production version is archived. `rollback` restores the previous production version. State is written atomically under `fcntl.flock`. |
| Promotion gate | same file, `evaluate_gate` | Checks, in order: the report is complete and aligned; it has at least 100 test rows; the model is **non-inferior** to the best baseline; the challenger is comparable to the champion (same evaluation, source, symbol, dataset hash and test window), otherwise the gate refuses; the challenger is non-inferior to the champion; and the live drift status is not `drift`. |
| Non-inferiority test | same file, `non_inferiority` | A Diebold-Mariano style one-sided test on per-row absolute-error differences, with a Newey-West (Bartlett) variance, against a relative MAE margin (1%, at 5% significance). |
| Audit log | same file, `audit.jsonl` and `verify()` | Every registration, gate decision (with its checks and statistics), promotion and rollback is appended as a hash-chained JSON line. `verify()` detects edited, deleted or reordered events. It also replays the log and checks that the replay gives the same stages, and it re-checks each artifact's digest. |
| API | [`routers/model_ops_router.py`](../apps/api/routers/model_ops_router.py) | `GET /api/v1/model-ops/registry` is read-only and operator-configured through `SENTINANCE_MODEL_REGISTRY_DIR`. It returns 503 unless the registry exists and its audit log verifies. It never creates directories. |
| Evaluation | [`apps/api/evals/drift_eval.py`](../apps/api/evals/drift_eval.py), [floors](../apps/api/evals/drift_thresholds.json), [workflow](../.github/workflows/mlops-drift-registry.yml) | Runs everything below. The workflow gates it, runs it twice and requires identical output, then posts the results to the PR, with log tails on failure. |

## Data and method

- **Sample:** `apps/api/data/btc_training_data.json`, 1,000 real hourly BTCUSDT
  bars from 2025-12-01 09:00 to 2026-01-12 00:00 UTC, pinned by SHA-256
  `43dd4dd0…7d8c`.
- **Split:** bars 0–499 are the training and drift reference period. The
  forecaster is fit on 0–399, its alpha is selected on 400–499, and then it is
  refit on 0–499. Bars 500–999 are the holdout.
- **Drift window:** 168 bars (one week). There are 300 null windows and 100
  windows per injected shift. All are moving-block bootstrap resamples of
  real reference rows from a random stream independent of the calibration seed.
- **Faults:** each is injected into the real holdout replay at offsets 100,
  200 and 300. A stale input feed serves the forecast made from a close 1, 3
  or 6 bars old. A biased output multiplies the forecast by `exp(k·σ)`, with
  σ the reference hourly return std.

## Results (local run, Python 3.13; CI reproduces them in the PR comment)

### Drift detection: calibrated thresholds against textbook cut-offs

| Injected shift (semi-synthetic) | Calibrated | Textbook (PSI 0.25, KS p < 0.01) |
| --- | ---: | ---: |
| none: false-alarm rate | **1.3%** | **32.3%** |
| volatility × 1.25 / 1.5 / 2 | 16% / 63% / 96% | 78% / 98% / 100% |
| volume × 1.5 / 2 / 3 | 38% / 82% / 100% | 95% / 100% / 100% |
| trend +0.25σ / 0.5σ / 1σ per bar | 98% / 100% / 100% | 100% / 100% / 100% |
| frozen feed on 5% / 10% / 20% of bars | 2% / 7% / 76% | 36% / 40% / 100% |

The textbook thresholds assume i.i.d. samples. On same-regime hourly windows
that keep real volatility clustering, they alarm on one week in three, and
their apparent extra power comes from that false-alarm rate. The
bootstrap-calibrated thresholds keep false alarms near the 0.5% per-feature
design level across four features.

### Real data, unmodified

- Against the fixed training reference, **21 of 28** holdout weeks (stride 12
  h) are flagged as drift. Most of the flags come from the intrabar range (20)
  and absolute returns (18). Hourly return std fell from 0.00505 in the
  reference period to 0.00327 in the holdout: the January 2026 market was
  about 35% calmer than December 2025. The model was trained on a different
  volatility regime from the one it serves.
- Against a rolling two-week reference, 6 of 28 weeks drift. This answers
  "did the market just change?" rather than "does it still look like the
  training data?". The registry's `no_live_drift` check uses this rolling
  reference, and at the last bar its status is `ok`.

### Live performance monitor (Page-Hinkley, delta 0.10, threshold 12)

| Fault (semi-synthetic) | Detected | Alarms before the fault | Median / max delay (bars) |
| --- | ---: | ---: | ---: |
| none (clean replay) | 0 alarms in 500 holdout bars and 992 reference-period bars | – | – |
| stale feed 1 / 3 / 6 bars | 3/3, 3/3, 3/3 | 0 | 33 / 67, 9 / 10, 7 / 9 |
| bias 0.5σ / 1σ / 2σ | 3/3, 3/3, 3/3 | 0 | 28 / 31, 10 / 13, 4 / 5 |

### Registry lifecycle on the real holdout forecasts

Test MAE over 500 hourly bars, in USD: last close 191.93, 24-hour moving
average 544.37, intercept-only drift model 191.96, ridge AR(1) (alpha 0.01)
191.96, and ridge AR(1) on a feed stale by 3 bars 401.67.

| Step | Gate | Failed checks | Production after |
| --- | --- | --- | --- |
| Promote the drift model | approved (+0.02% MAE vs last close, p < 0.001) | – | drift_v1 |
| Ridge AR(1) on a stale feed | refused (+109% MAE) | non-inferior to baseline, non-inferior to champion | drift_v1 |
| Ridge AR(1) scored on another test window | refused | comparable to champion | drift_v1 |
| Ridge AR(1) during an injected 2× volatility shock | refused | no live drift | drift_v1 |
| Ridge AR(1) in the live regime | approved | – | ridge_ar1_v2 |
| Serving fault: 3-bar stale feed from holdout bar 200 | alarm at bar 207, **rolled back** | – | drift_v1 |

The audit log holds 12 hash-chained events, and they verify. The evaluation
edits one event and checks that `verify()` rejects the log.

**Honest reading:** neither model beats last close on hourly BTC. The gate
promotes them because they are **non-inferior within 1% MAE**, not because
they add skill. This matches the LSTM backtest in #47, where no model beat
naive. The gate's job is to refuse regressions and incomparable evidence,
and it did both.

### Throughput (local, single thread, machine-dependent)

One drift assessment of a 168-bar window takes 1.13 ms at p50 and 1.18 ms at
p95, over 50 runs. Calibration (400 bootstrap resamples) takes 0.34 s. The
performance monitor handles about 1.6 M updates/s.

### Tests

59 tests pass, and one is skipped locally: the `main` route check, which needs
the full API dependencies and runs in the main CI job. They cover the
monitors, the registry, the evaluation, the API route and the PR comment.
Line coverage is 98% over the five new modules. The tests cross-check
`_quantile` against NumPy, and the KS statistic and the Kolmogorov survival
function against SciPy. They cover tampered, deleted and reordered audit
events, a tampered state file and artifact, six concurrent promotions, and
reports from the existing minute-bar `forecast_model` passing through the gate
unchanged.

## Limits

- The data is one symbol and 42 days. Drift power is measured only on
  injected shifts, because real drift has no ground-truth labels.
- The monitor barely sees a frozen feed on 5–10% of bars (2–7%). That failure
  belongs in data-quality checks on the price ledger (zero-volume, flat-bar
  share), not in distribution drift.
- The bias faults were detected 3/3 each, but with only three change points
  per fault, so the delays are indicative only.
- The registry uses a local filesystem. It serialises writers with `flock` on
  one host, and is not a replacement for a hosted registry such as MLflow's. It
  stores evaluation reports, not executable model artifacts, by design
  (see `experiment_registry.py`).
