# Market anomaly detection: online detector and labelled evaluation

**Status:** implemented and evaluated in CI on a real price sample with
**semi-synthetic labels**. Not deployed, and not connected to a live alerting
channel.

## Why

Until this change, `apps/api/anomaly_detection.py` flagged a bar when price
moved more than a fixed 5% or volume exceeded 3× its trailing mean. Nothing
measured whether those rules worked. On the pinned hourly BTCUSDT sample the
largest hourly move is 2.8%, so the price rule never fires. The volume rule,
meanwhile, fires on 46 of every 1,000 ordinary bars.

## What was built

[`apps/api/online_anomaly.py`](../apps/api/online_anomaly.py) is a streaming
detector that runs one pass per symbol, in O(1) time and memory per tick.

| Detector | Signal | Why it is built this way |
| --- | --- | --- |
| `return_shock` | Log return z-score against an exponentially weighted volatility (24-bar half-life) | The scale follows the volatility regime. A 1% bar is flagged in a quiet market and ignored in a volatile one, and a test checks exactly this. |
| `volume_burst` | One-sided z-score of log volume against its EWMA (48-bar half-life) | Log scale handles volume's heavy right tail. A volume drought is not an alarm. |
| `volatility_regime_shift` | One-sided CUSUM of squared returns, standardised by a slow (168-bar) reference volatility | Accumulates evidence over several bars, so it catches a sustained rise in volatility that no single bar would show. |

Design points:

- **Robust updates.** Each update is clipped at 3σ (Huber-style), so one
  outlier cannot inflate the volatility estimate and hide the next one. A test
  shows two 8σ jumps four bars apart. With clipping, both are flagged.
  Without it, the second is missed. The evaluation measures the same effect
  through the `online_unclipped` ablation.
- **Capped CUSUM input.** Each bar adds at most z² = 9 to the CUSUM. Before
  this cap, an early version raised 52 spurious regime alarms in the
  evaluation: a single spike and its reversal tripped the CUSUM one bar later.
  A regression test now covers that case.
- **Stream hygiene.** The detector rejects NaN, infinite or non-positive
  prices and negative volume, and counts each rejection. It also rejects
  out-of-order timestamps and ignores replayed ones idempotently. The number
  of symbols is bounded.
- **Checkpointing.** `snapshot()` produces JSON state of about 580 bytes per
  symbol. `restore()` resumes from it, and a test checks that a restored
  detector raises exactly the detections an uninterrupted one would.
- **API path.** `run_anomaly_detection` keeps the existing rules and adds the
  statistical alarms for the latest bar, using the calibrated thresholds
  (`HOURLY_BAR_CONFIG`). A unit test re-runs the calibration and fails if the
  pinned thresholds drift from what it selects.

## How it is evaluated

[`apps/api/evals/anomaly_eval.py`](../apps/api/evals/anomaly_eval.py)

- **Base series.** The real, pinned hourly BTCUSDT sample
  (`apps/api/data/btc_training_data.json`, 1,000 bars from 2025-12-01 to
  2026-01-12, SHA-256 `43dd4dd0…`). The loader refuses a file whose digest
  differs.
- **Labels.** The labels are semi-synthetic. Real data carries no anomaly
  labels, so four kinds are injected at random, non-overlapping positions:
  one-bar spikes that revert, persistent jumps, volume bursts (×4 to ×12), and
  48-bar volatility regimes (×2.5 to ×4). Price magnitudes are 5 to 10 times
  the real series' local 48-bar volatility.
- **Split.** Thresholds are chosen by grid search on bars 0–499 with seeds
  0–19. All reported numbers come from bars 500–999 with seeds 1000–1039.
  Nothing is tuned on the test half.
- **Scoring.** Scoring is event-level and type-aware. An event counts as
  detected only by an alarm of a kind that can detect it:
  - a return-shock alarm detects a price event;
  - a volume alarm detects a volume burst;
  - a regime alarm or a return-shock alarm detects a volatility regime.

  An alarm outside every matching window counts as a false positive. That
  includes alarms on genuine market moves in the real base series, so the
  primary precision figure is **conservative**. A second precision figure
  excludes alarms that fire identically on the un-injected series, because
  the correct label for those is unknown.
- **Comparators.** All detectors see identical inputs:
  - the shipped fixed rules (`heuristic`), unchanged;
  - a static z-score using the calibration half's global statistics, with its
    own calibrated thresholds;
  - the online detector without clipping, as an ablation.
- **Gate.** CI fails if any floor in
  [`anomaly_thresholds.json`](../apps/api/evals/anomaly_thresholds.json) is
  missed. The same applies if a second run's scores differ from the first.

## Results

Measured locally on 2026-12-29 (Python 3.13). CI
[run 52611523565](https://github.com/HuLaxx/Sentinance/actions/runs/52611523565)
(Python 3.11) reproduced every number except throughput exactly, and a second
run in the same job gave identical scores.

| Detector | Precision | Precision excl. base-series alarms | Recall | F1 (seed mean ± sd) | Volatility-shift delay, median / p90 (bars) | Clean-data alarms per 1,000 bars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **online** | 0.665 | 0.985 | 0.591 | **0.626** (0.602 ± 0.126) | 8 / 30.7 | 10 |
| online, unclipped | 0.545 | 0.965 | 0.483 | 0.512 (0.492 ± 0.152) | 6 / 21.4 | 8 |
| static z-score | 1.000 | 1.000 | 0.320 | 0.485 (0.447 ± 0.245) | 11 / 27.1 | 0 |
| shipped heuristic | 0.079 | 1.000 | 0.310 | 0.126 (0.122 ± 0.098) | 16 / 22.0 | 46 |

Recall by injected type (203 events over 40 test seeds):

| Detector | Price spike (57) | Price jump (49) | Volume burst (49) | Volatility shift (48) |
| --- | ---: | ---: | ---: | ---: |
| **online** | 0.526 | 0.469 | 0.469 | 0.917 |
| online, unclipped | 0.368 | 0.347 | 0.469 | 0.771 |
| static z-score | 0.193 | 0.143 | 0.143 | 0.833 |
| shipped heuristic | 0.000 | 0.000 | 0.857 | 0.438 |

The calibrated thresholds are a return z of 7.0, a volume z of 3.0 and a
CUSUM h of 24. The online detector beat the shipped heuristic on 40 of 40
test seeds.

The online detector ran at 339,819 ticks per second in CI on synthetic data:
200,000 Gaussian random-walk ticks over 50 symbols, single-threaded and in
process. Per-update latency was p50 2.98 µs, p95 3.17 µs and p99 4.35 µs.
Locally it ran at about 350,000 ticks per second. This is the detector's own
cost, not an end-to-end latency.

### What the numbers say, and what they do not

- **The shipped price rule is blind at this frequency.** It caught none of
  the 106 injected price events. These are 5–10σ moves of roughly 1.5–4.5%, and
  the rule only fires above 5%.
- **The volume heuristic is better at catching volume bursts.** It has
  recall 0.857 against 0.469 for the online detector. The cost is 4.6 times
  the clean-data alarm rate and 0.079 precision. A shorter volume memory was
  tried during calibration. It raises volume recall to 0.79 but drops
  calibration precision to 0.21 (6-bar half-life, volume z 2.0), because ×4 bursts on quiet hours look
  like ordinary intraday swings in this sample. The 48-bar memory was kept.
  Volume recall is the weakest number here and is still open.
- **Adaptation is what generalises.** The static z-score scored higher on
  the calibration half (F1 0.854 against 0.795) but lower on the later test
  half (0.485 against 0.626). Fixed statistics do not carry across
  volatility regimes.
- **Clipping is worth about 0.11 F1.** Removing it lowers recall for every
  price-type event. Most false positives are real market moves. About a third
  of all alarms (126 of 388) also fire on the un-injected series. Excluding
  them gives a precision of 0.985.
- **Real alarms can be checked.** The largest alarms on the unmodified
  sample are listed in the report under `real_data_top_alarms`. They include
  +2.0% at 2025-12-26 02:00 UTC (7.0σ, with a volume burst) and −1.6% at
  2025-12-29 09:00 UTC (−7.15σ). These are genuine hourly BTC moves, not
  injected ones.
- **Limits.** The evaluation covers one symbol, one 42-day window and one
  bar frequency. The labels are injected, so real anomalies with other shapes,
  such as slow manipulation or exchange outages, are not covered. The
  thresholds are calibrated for hourly bars. The API applies them to whatever
  history it holds, which may be sampled at a different rate.

## Reproduce

```bash
cd apps/api
PYTHONPATH=. python -m evals.anomaly_eval --gate --output report.json --markdown report.md
PYTHONPATH=. pytest -o addopts="" -q tests/unit/test_online_anomaly.py tests/unit/test_anomaly_eval.py
```

The `Anomaly Detection Evaluation` workflow
([`anomaly-eval.yml`](../.github/workflows/anomaly-eval.yml)) runs both on
every pull request that touches these files. It posts the results table to
the PR, with log tails on failure, and uploads `report.json` as an artifact.
