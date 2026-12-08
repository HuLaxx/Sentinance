# P2 LSTM walk-forward backtest

**Question:** on a real, fixed sample of hourly BTCUSDT prices, does a PyTorch
LSTM forecast the next hourly close better than a naive "last close" forecast
when it is evaluated walk-forward, the way it would be used?

**Answer on this sample: no.** No model (LSTM, ridge autoregression or drift)
beat the naive forecast, and no difference from naive is statistically
significant. That is the expected result for hourly crypto prices, which are
close to a random walk. The value of this work is the evaluation harness:
it is leakage-tested, deterministic and gated in CI. It would catch a model
that only looked good because of look-ahead or a lucky seed.

## Data

| | |
| --- | --- |
| File | [`apps/api/data/btc_training_data.json`](../apps/api/data/btc_training_data.json) |
| SHA-256 (pinned in code) | `43dd4dd00c22803c367a3b646f10b198d8dbaeb22059e0b32042a0fdfa717d8c` |
| Content | 1,000 contiguous BTCUSDT 1-hour candles (OHLCV) |
| Range (candle open times, UTC) | 2025-12-01 09:00 → 2026-01-12 00:00 |
| Close range | 84,483.79 – 94,449.62 USD |
| Provenance | Committed with the repository's initial commit. The schema and values match Binance `/api/v3/klines` output, but the collection run was not recorded. It is treated as a fixed historical sample, not a licensed benchmark. |

The loader rejects a hash mismatch, gaps, duplicates, disorder, non-positive
prices, high/low values that do not bound open/close, and negative volume.

## Design

Code: [`apps/ml/backtest`](../apps/ml/backtest).

- **Task:** one-step-ahead forecast of the next hourly close. Every model
  predicts the next log return, which is converted to a price:
  `close[t] · exp(r̂)`.
- **Inputs:** the last 24 hours of log return, log(high/low) range and
  log(1 + volume).
- **Timing:** a forecast made at the close of candle `t` sees only candles up to
  `t`. The tests mutate every candle after a forecast origin and require all
  earlier forecasts to stay bit-for-bit identical. A control check shows the
  mutation does reach later forecasts, and a boundary check shows the test is
  tight to the hour.
- **Walk-forward:** the last 336 hours (14 days) are forecast in 7 folds of 48
  hours. Each fold trains a fresh model on every earlier sample (expanding
  window, 639 → 927 samples) and never sees test data during fitting.
- **Models**
  - `naive_last_close`: next close = last close (the baseline).
  - `drift`: last close × exp(mean training return).
  - `ridge_window`: ridge regression on the same 24×3 windows. Inputs are
    standardised on training data, and the penalty is chosen from 0.1 to 1e5
    on a chronological validation tail.
  - `lstm_seed{0,1,2}`: `torch.nn.LSTM` (1 layer, 32 hidden units) with a
    linear head, AdamW and MSE on standardised targets. Each fold
    early-stops on the newest 15% of its training window (max 60 epochs,
    patience 8), then refits on the whole window for the chosen number of
    epochs. Runs use fixed seeds, one CPU thread and
    `torch.use_deterministic_algorithms(True)`.
  - `lstm_seed_ensemble`: mean of the three seeds' predicted returns.
- **Metrics:** MAE, RMSE, MAPE and mean error in USD; directional accuracy
  over hours where both the forecast and the actual close moved; RMSE skill
  `1 − RMSE/RMSE_naive`; and a two-sided Diebold-Mariano test against naive
  (squared loss, horizon 1, Harvey-Leybourne-Newbold correction, normal
  approximation).
- **CI gate:** every metric must be finite, there must be exactly 336
  forecasts per model, and each LSTM seed's MAE must be ≤ 1.5× naive. The gate
  catches a broken training loop. It deliberately does **not** require the
  LSTM to beat naive, because that would turn a research result into a
  flaky test.

## Results

CI run [48157028314](https://github.com/HuLaxx/Sentinance/actions/runs/48157028314)
on commit `8544ab4`: `ubuntu-latest`, Python 3.11.18, torch 2.5.1+cpu,
NumPy 2.1.3. The backtest wall time was 18.1 s for all models and three seeds.

| Model | MAE (USD) | RMSE (USD) | MAPE % | RMSE skill vs naive | Direction acc. (calls) | DM stat vs naive (p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_last_close` | 195.50 | 288.77 | 0.216 | +0.0000 | n/a | — |
| `drift` | 195.53 | 288.83 | 0.216 | −0.0002 | 0.497 (336) | +0.18 (0.854) |
| `ridge_window` | 195.84 | 289.39 | 0.216 | −0.0022 | 0.500 (336) | +0.93 (0.354) |
| `lstm_seed0` | 195.89 | 289.34 | 0.216 | −0.0020 | 0.482 (336) | +0.92 (0.357) |
| `lstm_seed1` | 196.02 | 288.86 | 0.217 | −0.0003 | 0.500 (336) | +0.10 (0.921) |
| `lstm_seed2` | 197.44 | 290.11 | 0.218 | −0.0046 | 0.491 (336) | +1.11 (0.268) |
| `lstm_seed_ensemble` | 196.35 | 289.28 | 0.217 | −0.0018 | 0.473 (336) | +0.66 (0.512) |

Across the three seeds, the LSTM's MAE was 196.45 ± 0.70 USD, its RMSE was
289.44 ± 0.52 USD and its RMSE skill was −0.0023 ± 0.0018.

**Reading the results**

- Every learned model is within 0.5% of naive RMSE, and every
  Diebold-Mariano p-value is above 0.26. The models are statistically
  indistinguishable from the random walk on this sample.
- Directional accuracy is 47–50%, which is no better than a coin.
- The spread across seeds (MAE 195.9–197.4) is larger than any model's gap to
  naive. A single-seed "win" here would be noise, so the harness always
  reports several seeds.
- The ridge penalty went to the top of the grid (1e5) in 5 of 7 folds. That
  shrinks it to drift and is itself evidence that the windows carry no
  usable linear signal.
- The LSTM's early stopping usually picked very few epochs. Per fold, the
  epochs chosen were 1, 1, 3, 1, 3, 18, 3 for seed 0; 6, 10, 5, 7, 12, 24, 24
  for seed 1; and 1, 6, 34, 1, 2, 22, 22 for seed 2 (CI run 48157839774).
  Validation loss stops improving almost at once when there is nothing to
  learn.

**Evidence that the LSTM can learn when there is signal.** The same
`LSTMForecaster` passes two synthetic learning tests in the same CI run:

- On an AR(1) series (φ = 0.7) it beats the zero forecast with an RMSE ratio
  below 0.85. The theoretical optimum is about 0.71.
- On `y = |x_last| − E|x| + noise` it beats ridge by more than 20% RMSE. This
  signal has zero linear correlation with the inputs, so it is a nonlinear
  pattern that a linear model cannot capture.

The flat result on BTC therefore comes from the data, not from a broken model.

**Repeatability.** In the same run, seed 0 was rerun in a fresh process and
produced 336 identical forecasts. A second CI run on a different job,
[48157839774](https://github.com/HuLaxx/Sentinance/actions/runs/48157839774)
on commit `56aa344`, reproduced every number in the table exactly. It also
passed 27 of 27 tests at 99% coverage. The NumPy baselines also reproduce exactly
on a different machine (local Python 3.13, NumPy 2.5.3).

## Tests

27 tests in run 48157028314, all passing. Line coverage of
`apps/ml/backtest` was 99%.

| Area | What is checked |
| --- | --- |
| Dataset | hash pin; tamper rejection; seven malformed-candle cases; window and target alignment |
| Walk-forward | fold coverage and expansion; naive MAE/RMSE recomputed independently from the raw JSON; no look-ahead for drift and ridge, with a control and a boundary check; metric and Diebold-Mariano maths |
| LSTM | bit-for-bit repeatability per seed and a different result for a different seed; AR(1) and nonlinear learning; no look-ahead through the full walk-forward; end-to-end report |
| Gate | a broken model (non-finite metric, wrong count, MAE ratio too high) is flagged |

Workflow: [`.github/workflows/p2-lstm-backtest.yml`](../.github/workflows/p2-lstm-backtest.yml).
It runs on pull requests and on pushes to `improve/**` branches that touch
the backtest. The JSON report, the Markdown table, `predictions.csv`,
coverage XML and logs are uploaded as `lstm-walk-forward-evidence`.

## Reproduce

```bash
cd apps/ml/backtest
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-backtest.txt
REQUIRE_TORCH=1 python -m pytest -v
python run_backtest.py --seeds 0 1 2 --gate --out-dir report
python run_backtest.py --no-lstm   # baselines only, NumPy only
```

## Limitations

- This is one 1,000-hour sample with a 14-day test window, in one market
  regime. Results describe this sample only. They are not live performance,
  not trading profitability and not evidence about other periods or assets.
- The data's collection run is not recorded (see Provenance), and there are
  no arrival-time stamps, so the backtest uses event time.
- The LSTM hyperparameters are fixed a priori and were not tuned. A tuned
  model would need a nested validation scheme to stay honest.
- The serving path ([`apps/api/models/lstm_model.py`](../apps/api/models/lstm_model.py))
  is still the documented mock. This work evaluates a model; it does not
  deploy one, and no model artifact is registered.
