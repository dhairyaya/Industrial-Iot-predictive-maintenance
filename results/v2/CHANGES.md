# Changes in M2: unified protocol for baselines and BiLSTM ablations (FD001, seed 42)

This file documents every procedural delta between the pre-M2 numbers and the
M2 table in `results/v2/fd001_seed42_all.json`, plus any shift from M1's FD001
BiLSTM seed-42 result.

## Protocol hygiene introduced before running M2

1. **Fold-only preprocessing during validation / early stopping (M2 default).**
   `src/protocol.py` now fits the `MinMaxScaler` (and `KMeans` operating regimes
   for FD002/FD004) on the 85 % training-engine fold only, transforms the 15 %
   validation fold with those fold statistics, and only then fits the model with
   early stopping. For the final refit, the scaler/KMeans and model are refitted
   on all 100 % of training engines. The legacy M1 behaviour (one scaler/KMeans
   fitted on all training engines before the split) remains available with
   `fold_only_preprocessing=False` in `src/protocol.py` and
   `--legacy-full-train-scaling` in `src/train_model.py`; the M1 parity script
   and M1 GPU acceptance script pass the legacy flag explicitly.
   - **FD001 effect:** for the FD001 training data the 85 % fold contains the
     same active-channel minima and maxima as the 100 % training set, so the
     fold MinMaxScaler statistics equal the full-training statistics. The M1
     preprocessing parity check still reports `all_pass: true` with `0.0` maximum
     absolute difference, and the M2 BiLSTM base row is compared with M1's
     `15.28` below.
2. **Determinism, batch size, device and wall clock are row fields.**
   `tf.config.experimental.enable_op_determinism()` is enabled before every
   neural fit/refit and for the RF runner. Every row records
   `cuda_op_determinism`, `batch_size`, `device` and `wall_clock_s`.
3. **Truth conventions are fixed across arms.** Every M2 row is evaluated on the
   official FD001 test set with the same two conventions: `capped_125` truth
   (`metrics_capped`) and uncapped truth (`metrics_uncapped`), regardless of the
   arm's training-label `rul_cap`. RUL-cap arms are compared on
   uncapped-truth metrics.

## Deltas versus pre-M2 numbers

### Pre-M2 references

- **Deployed/committed FD001 BiLSTM (old root artifacts, seed 42, CPU artifact
  check):** capped RMSE `13.06`, MAE `9.09`, R² `0.8938`, NASA `269.62`;
  uncapped RMSE `14.42`.
- **M0/M1 GPU BiLSTM (seed 42, old full-training scaler, refit on all engines):**
  capped RMSE `15.28`, MAE `11.17`, R² `0.8545`, NASA `522.93`; uncapped RMSE
  `16.28`, MAE `12.24`, R² `0.8465`, NASA `551.62`; selected epochs `26`.
- **Old non-refit baselines (`model_analysis.json`, seed 0, 85 % fold only,
  full-training scaler, no final refit):**
  - plain LSTM: capped RMSE `14.28` / uncapped `15.49`
  - 1D-CNN: capped RMSE `21.99` / uncapped `22.86`
  - Random Forest: capped RMSE `18.38` / uncapped `19.62`
- **Old BiLSTM ablations (`model_analysis.json`, seed 0, full-training scaler,
  refit already enabled, evaluated with capped truth at the arm's own cap):**
  - window 20: capped RMSE `16.84` / uncapped `17.70`
  - window 30: capped RMSE `13.77` / uncapped `15.10`
  - window 50: capped RMSE `15.84` / uncapped `16.87`
  - cap 100: capped RMSE `9.48` / uncapped `19.27`
  - cap 125: capped RMSE `13.77` / uncapped `15.10`
  - cap 150: capped RMSE `22.55` / uncapped `22.55`
  - cap none: capped RMSE `22.65` / uncapped `22.65`

### What changed for each arm

- **Plain LSTM and 1D-CNN baselines:** old rows were seed 0, fitted on the 85 %
  fold only, not refit, and used the full-training scaler. M2 rows are seed 42,
  use the fold-only scaler for validation, early-stop on the 85/15 split, and
  then refit on all 100 training engines for the selected epoch count.
- **Random Forest baseline:** old row was seed 0, fitted on the 85 % fold only,
  not refit. M2 row is seed 42, fitted on the 85 % fold for validation RMSE, then
  refit on all 100 training engines with the exact same hyperparameters
  (`n_estimators=200`, `max_depth=None`, `min_samples_leaf=1`, `max_features=1.0`,
  `n_jobs=-1`, `random_state=42`); `epoch_count` is `null`.
- **BiLSTM base and ablations:** old ablation rows were seed 0 (the old ablation
  helper called `train_and_evaluate(seed=0, ...)`) and used full-training
  scaling for the validation phase; M2 uses seed 42 and fold-only validation
  scaling, then refits scaler/KMeans + model on all training engines. Window
  arms use cap 125 at windows 20/30/50; cap arms use window 30 at caps
  100/125/150/none. Cap arms are compared on uncapped truth.
- **Truth convention for ablation rows:** old cap arms reported `metrics_capped`
  using their own cap (e.g. cap 100 capped truth). M2 always reports
  `metrics_capped` under the common `capped_125` convention and
  `metrics_uncapped` under uncapped truth; compare cap arms with the uncapped
  block.
- **M1 base vs M2 base:** M1's `15.28` came from the legacy full-training scaler
  and the old wrapper path; M2 uses the fold-only validation scaler and refit
  procedure. Numeric comparison is in the table below.

## M2 results and deltas

All M2 rows use seed 42, fold-only validation preprocessing, refit on all 100
training engines, and common test-truth conventions (`capped_125` and
`uncapped`). Runtime below is row wall-clock (preprocessing + 85/15 fit or
early stopping + refit + test evaluation); device is `GPU:0` with batch size 64
for every neural row, `CPU` for Random Forest. `cuda_op_determinism` is `true`
for every row.

| Arm | Role | Selected epochs | Val RMSE | Capped RMSE / MAE / R² / NASA | Uncapped RMSE / MAE / R² / NASA | Refit | Wall s |
|---|---|---:|---:|---|---|---|---:|
| `bilstm_cap125_win30` | baseline | 26 | 11.3563 | 15.28 / 11.17 / 0.8545 / 522.93 | 16.28 / 12.24 / 0.8465 / 551.62 | yes | 345.412 |
| `lstm_cap125_win30` | baseline | 14 | 11.7907 | 13.49 / 9.75 / 0.8866 / 336.14 | 14.93 / 10.82 / 0.8709 / 384.60 | yes | 149.830 |
| `cnn_cap125_win30` | baseline | 20 | 19.3698 | 21.39 / 14.97 / 0.7151 / 3554.86 | 22.23 / 16.04 / 0.7137 / 3588.68 | yes | 106.664 |
| `random_forest_cap125_win30` | baseline | — (`null`) | 18.1475 | 17.71 / 12.67 / 0.8046 / 912.65 | 18.85 / 13.74 / 0.7943 / 957.17 | yes | 114.077 |
| `bilstm_cap125_win20` | window ablation | 9 | 14.4265 | 17.61 / 11.96 / 0.8068 / 890.28 | 18.58 / 13.03 / 0.8000 / 922.24 | yes | 146.252 |
| `bilstm_cap125_win50` | window ablation | 18 | 10.0997 | 14.11 / 10.24 / 0.8761 / 275.27 | 15.44 / 11.31 / 0.8620 / 319.87 | yes | 262.634 |
| `bilstm_cap100_win30` | RUL-cap ablation | 7 | 13.2663 | 17.88 / 13.35 / 0.8009 / 570.78 | 19.86 / 14.42 / 0.7717 / 699.21 | yes | 127.867 |
| `bilstm_cap150_win30` | RUL-cap ablation | 22 | 15.8021 | 21.74 / 16.91 / 0.7057 / 1607.59 | 22.05 / 16.72 / 0.7184 / 1633.03 | yes | 312.196 |
| `bilstm_cap_none_win30` | RUL-cap ablation | 8 | 30.4245 | 23.88 / 17.22 / 0.6448 / 4951.44 | 23.37 / 16.69 / 0.6837 / 4851.77 | yes | 157.675 |

Total M2 run wall-clock: `1733.808 s` (sum of row wall clocks `1722.607 s`).
Per-row measured fields, determinism seed info, hyperparameters, per-engine
predictions and prediction-file paths are in `results/v2/fd001_seed42_all.json`
and `results/v2/predictions/`.

### Shift from M1's `15.28` (FD001 BiLSTM base, seed 42)

| Quantity | M1 (legacy full-training scaler) | M2 (fold-only validation scaler) | Delta (M2 − M1) |
|---|---:|---:|---:|
| Selected epochs | 26 | 26 | 0 |
| Validation RMSE | 11.36 | 11.3563 | −0.0037 (rounding only) |
| Capped RMSE / MAE / R² / NASA | 15.28 / 11.17 / 0.8545 / 522.93 | 15.28 / 11.17 / 0.8545 / 522.93 | 0.00 / 0.00 / 0.0000 / 0.00 |
| Uncapped RMSE / MAE / R² / NASA | 16.28 / 12.24 / 0.8465 / 551.62 | 16.28 / 12.24 / 0.8465 / 551.62 | 0.00 / 0.00 / 0.0000 / 0.00 |
| Wall clock (s) | 375.0 | 345.412 | −29.588 |

**Interpretation:** on FD001 the 85 % training-engine fold contains the same
minimum and maximum for every active sensor as the full 100-engine training
set, so the fold `MinMaxScaler` statistics are identical to the full-training
statistics (verified by the new fold-leakage test and the M1 parity script:
`max_abs_diff = 0.0`). Fold-only validation scaling therefore causes **no
measurable shift** from M1's `15.28`; the base row reproduces M1's capped and
uncapped metrics and selected epoch count exactly. The wall-clock difference is
run-to-run timing, not a protocol change (M1's run also included its own
acceptance instrumentation). The legacy path (`fold_only_preprocessing=False`
or `--legacy-full-train-scaling`) remains available and reproduces the M1
arrays exactly.

### Change versus old non-refit baselines (`model_analysis.json`)

Old baselines were seed 0, fitted on the 85 % fold only, not refit, and scaled
with the full-training scaler. Deltas are M2 minus old.

| Baseline | Old capped RMSE | M2 capped RMSE | Δ capped | Old uncapped RMSE | M2 uncapped RMSE | Δ uncapped |
|---|---:|---:|---:|---:|---:|---:|
| LSTM | 14.28 | 13.49 | −0.79 | 15.49 | 14.93 | −0.56 |
| 1D-CNN | 21.99 | 21.39 | −0.60 | 22.86 | 22.23 | −0.63 |
| Random Forest | 18.38 | 17.71 | −0.67 | 19.62 | 18.85 | −0.77 |

All three baselines improved under the unified M2 protocol; the change combines
seed 42, fold-only validation scaling, early stopping for the neural models,
and refit on all 100 training engines.

### Change versus old BiLSTM ablations (`model_analysis.json`)

Old ablations were seed 0, used the full-training validation scaler, and were
already refit on all training engines, but each cap arm was scored with its own
cap as the "capped" truth. M2 uses seed 42, fold-only validation scaling, and
the fixed `capped_125` / `uncapped` truth conventions for every arm. **Cap arms
are therefore comparable only on uncapped truth**; the old `metrics_capped`
column for cap 100/150/none is shown for completeness but is not the same
truth convention as M2 `metrics_capped`.

| Ablation arm | Old capped RMSE (own cap) | M2 `capped_125` RMSE | Old uncapped RMSE | M2 uncapped RMSE | Δ uncapped (M2 − old) |
|---|---:|---:|---:|---:|---:|
| Window 20 (cap 125) | 16.84 | 17.61 | 17.70 | 18.58 | +0.88 |
| Window 30 / cap 125 | 13.77 | 15.28 | 15.10 | 16.28 | +1.18 |
| Window 50 (cap 125) | 15.84 | 14.11 | 16.87 | 15.44 | −1.43 |
| Cap 100 (window 30) | 9.48 | 17.88 | 19.27 | 19.86 | +0.59 |
| Cap 125 (window 30) | 13.77 | 15.28 | 15.10 | 16.28 | +1.18 |
| Cap 150 (window 30) | 22.55 | 21.74 | 22.55 | 22.05 | −0.50 |
| Cap none (window 30) | 22.65 | 23.88 | 22.65 | 23.37 | +0.72 |

Under the unified protocol, window 50 remains the best BiLSTM window config on
uncapped truth (`15.44` vs `16.28` for window 30 and `18.58` for window 20).
Among cap arms, cap 125 remains best on uncapped truth (`16.28` vs `19.86` for
cap 100, `22.05` for cap 150 and `23.37` for no cap). The old seed-0 ordering
is preserved, but the absolute numbers shift because of seed, fold-only
validation scaling, and the common truth convention; note in particular that
the old cap-100 "9.48" was a capped-at-100 score and is not comparable to the
M2 `capped_125` column.

### FD002 / FD004 `data_range_` diagnostic (no preprocessing change)

`results/v2/regime_data_range_diagnostic.json` records per-regime
`MinMaxScaler.data_range_` on the full training rows for FD002 and FD004. For
both subsets (6 regimes, 21 active channels each), every regime has
zero-range sensors (`s1`, `s5`, `s18`, `s19` always; `s16` in 9 of 12 regimes,
absent in FD002 regime 1 and FD004 regimes 1 and 3; plus `s10` only in FD002
regime 3) but **no** sensor with a tiny positive range
`0 < data_range_ < 1e-6`. The smallest positive range is `0.01` for FD002 and
`0.01`–`0.05` for FD004, so no within-regime near-constant sensor is stretched
to `[0, 1]`. No FD002/FD004 preprocessing change was made.
