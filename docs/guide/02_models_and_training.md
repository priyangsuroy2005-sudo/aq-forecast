# 02 Models and training

Files covered: `src/losses.py`, `src/models.py`, `src/train.py`, `src/ckpt_name.py`, plus the parts of `src/features.py` used by training (window scaling, demeaning).

## 30-second explanation
Two small PyTorch networks, an LSTM and a dilated 1-D CNN, read a (72 h × 12 features) window and output 24 hours × 3 quantiles.
- They are trained with the pinball (quantile) loss.
- The final models predict the **change** from the last observed PM2.5 (residual), divided by that window's own variability (window scaling, `pm_scale = max(pm_std, 3.0)`).
- Training uses Adam with gradient clipping. After every epoch it measures the pinball loss in µg/m³ on all validation-city windows pooled, and keeps the best epoch (early stopping, patience 6).
- Every setting goes into the checkpoint and into its file name, so two set-ups can never overwrite each other.

---

## 1. `src/losses.py`

**30 s:** one function, the quantile (pinball) loss.

| Function | Signature → returns | What |
|---|---|---|
| `pinball_loss` | `(pred (B,H,Q), target (B,H), quantiles) -> scalar` | err = target − pred; loss = mean over all of max(q·err, (q−1)·err). |

**Why pinball?** For a single quantile q, the value that minimises the expected pinball loss is the q-th quantile of the target distribution.
- q = 0.1, 0.5, 0.9 (`config.yaml quantiles`), so the three outputs learn the 10th, 50th and 90th percentiles.
- For q = 0.5 it equals 0.5 × absolute error, so the median output minimises MAE.

---

## 2. `src/models.py`

**30 s:** two forecasters with the same interface, `forward(x, x_future=None) -> (B, 24, 3)`; a factory `build_model`; and helpers that turn raw outputs into µg/m³ quantiles and build the matching training target.

Constants: `DEC_HIDDEN = 64`, `MLP_WIDTH = 128` (used only by future-weather models).

### 2.1 `LSTMForecaster(n_features, hidden, layers, out_len, n_q, dropout=0.1, residual=False, window_scale=False, n_future=0)`
Final configuration: `n_features=12, hidden=64, layers=2, out_len=24, n_q=3, dropout=0.1, residual=True, window_scale=True, n_future=0`.

| Layer | Shape in → out |
|---|---|
| `nn.LSTM(12, 64, 2, batch_first=True, dropout=0.1)` (dropout between the 2 layers) | (B, 72, 12) → (B, 72, 64) |
| take the last time step `out[:, -1]` | (B, 64) |
| `head = nn.Linear(64, 72)` | (B, 72) |
| `.view(-1, 24, 3)` | (B, 24, 3) |
| if `residual and not window_scale`: add `x[:, -1:, 0:1]` (last scaled PM2.5) | (B, 24, 3) |

With `n_future > 0` (not used by the final models), the LSTM state is bridged into a 1-layer decoder LSTM (`n_future → 64`) that runs over the 24 future-weather steps, followed by `step_head = Linear(64, 3)`.

**Parameter count, computed with `build_model` (matches `docs/V1_FACTS.md`):**

| Parameter | Shape | Count |
|---|---|---|
| lstm.weight_ih_l0 | (256, 12) | 3,072 |
| lstm.weight_hh_l0 | (256, 64) | 16,384 |
| lstm.bias_ih_l0 + bias_hh_l0 | 2 × (256,) | 512 |
| lstm.weight_ih_l1 | (256, 64) | 16,384 |
| lstm.weight_hh_l1 | (256, 64) | 16,384 |
| lstm.bias_ih_l1 + bias_hh_l1 | 2 × (256,) | 512 |
| head.weight | (72, 64) | 4,608 |
| head.bias | (72,) | 72 |
| **Total** | | **57,928** |

(256 = 4 gates × 64 hidden units.) With the future block (9 columns) the total is 72,643.

### 2.2 `CNNForecaster(...)`, same arguments
Blocks: `layers + 2 = 4` times [`Conv1d(ch, 64, kernel_size=3, padding=d, dilation=d)`, `ReLU`, `Dropout(0.1)`] with d = 1, 2, 4, 8.

| Step | Shape in → out |
|---|---|
| `x.transpose(1, 2)` | (B, 72, 12) → (B, 12, 72) |
| 4 dilated conv blocks (padding = dilation keeps length 72) | (B, 12, 72) → (B, 64, 72) |
| concat [last step `h[:, :, -1]`, time mean `h.mean(2)`] | (B, 128) |
| `head = nn.Linear(128, 72)`, `.view(-1, 24, 3)` | (B, 24, 3) |
| residual add as in the LSTM (only when not window-scaling) | (B, 24, 3) |

**Receptive field:** 1 + 2·(1 + 2 + 4 + 8) = 31 hours. The padding is symmetric (non-causal) inside the window, which is harmless because the whole window is past data (`docs/V1_FACTS.md`). The time mean lets the head see all 72 hours.

| Parameter | Shape | Count |
|---|---|---|
| conv.0 weight + bias | (64, 12, 3) + (64,) | 2,368 |
| conv.3 weight + bias | (64, 64, 3) + (64,) | 12,352 |
| conv.6 weight + bias | (64, 64, 3) + (64,) | 12,352 |
| conv.9 weight + bias | (64, 64, 3) + (64,) | 12,352 |
| head weight + bias | (72, 128) + (72,) | 9,288 |
| **Total** | | **48,712** |

With the future block (an MLP over [128 features + 24×9 future values] → 128 → 72), the total is 92,872.

### 2.3 Functions

| Function | Signature → returns | What and why |
|---|---|---|
| `build_model` | `(name, n_features, cfg, residual=False, window_scale=False, n_future=0) -> nn.Module` | Reads `hidden`, `layers` and `dropout` from `cfg["training"]`, `out_len` from `cfg["window"]` and `n_q` from `cfg["quantiles"]`. Raises if `window_scale` is set without `residual`, or if the name is unknown. |
| `to_ugm3_quantiles` | `(out, last_pm, pm_scale, scaler, window_scale) -> (B,H,Q)` µg/m³ | Window-scaled: `last_pm + pm_scale · out`. Otherwise: out · std_pm + mean_pm (global scaler). Then **sorts** along Q, so q10 ≤ q50 ≤ q90 (no quantile crossing). Every metric, plot and app call goes through it. |
| `training_target` | `(y_scaled, last_pm, pm_scale, scaler, window_scale)` | Window-scaled: (y_raw − last_pm) / pm_scale. Otherwise: `y_scaled`. Dividing by a positive number keeps quantiles valid. |
| `future_noise_std` | `(out_len, noise) -> (H,)` | noise · h / 24: forecast error that grows with lead hour. |
| `add_future_noise_torch` | `(xf, noise)` | Training only: adds Gaussian noise to the future block (torch RNG). |
| `add_future_noise_numpy` | `(xf, noise, seed=123)` | Evaluation: the same noise with a fixed seed, so "realistic weather" scores are reproducible. |

---

## 3. Residual output, window scaling, `pm_std`, `pm_scale`, floor

- **Residual (`--residual`, `_res`):** the network predicts the change from the last observed value. Without window scaling the last scaled PM2.5 is added inside the network.
- **Window scaling (`--window-scale`, `_ws`, needs `--residual`):**
  - Training target: d = (y − last_pm) / pm_scale.
  - Forecast: last_pm + pm_scale · d.
  - Why (from `features.scale_from_std` and the `models.py` docstring): cities differ hugely in PM2.5 level and variability. Dividing by the window's own spread makes a clean city and a polluted city look alike to the network.
- **pm_std:** the population std of the 72 raw input hours (`features.window_pm_std`). It uses past hours only.
- **pm_scale:** max(pm_std, floor).
- **floor:** default 3.0 µg/m³ (`PM_SCALE_FLOOR`). It stops near-constant clean windows from being divided by almost 0.
  - **v1.1 change:** the `.npz` stores the raw `pm_std`, and the floor is applied at load time from the checkpoint's `scale_floor`.
  - This let the floor be tuned (1.5 or 5.0) without rebuilding windows.
  - Floor 3.0 reproduces v1 bit for bit (sanity check 8; `tests/test_v1_1.py::TestScaleFloor`).
  - `train.pm_scale_t` is the torch version: `torch.clamp(pm_std, min=floor)`.

## 4. Demeaning (`--demean pressure,temperature,humidity`, `_dm-...`)
`features.demean_features` subtracts, for each listed feature, its mean over the 72 hours of that window (in scaled units). It is applied identically in training (`train.load_group`), evaluation (`evaluate.prepare_inputs`), live mode and the dashboard. The final models demean all three.

## 5. Augmentation (`--augment`, `_aug`), v1.1; **not used by any final model**
`train.augment_batch` works on each training batch.
- **Rescale:** draw a ~ U(0.7, 1.4) per window and multiply the raw input and target PM2.5 by a.
- **Noise:** add Gaussian noise with std = 0.02 × the new `pm_std` to the input PM2.5 only.
- **Consistency:** rescale `last_pm` and `pm_std` by a, so the window-scale target stays consistent.

It is training-only and uses torch's RNG. It is refused on v1 window files (no `pm_std`). It was not among the 7 tuning runs in `scripts/tuning_runs.json`.

---

## 6. `src/train.py`

**30 s:** parses flags; loads `train`, `same_val` and `valcity` windows (never `heldout`); builds the model; trains with Adam; after every epoch computes the pinball loss in µg/m³ on all validation-city windows pooled; saves the checkpoint when that improves; stops after 6 epochs without improvement.

### 6.1 Every flag

| Flag | Default | Effect | In file name |
|---|---|---|---|
| `--model {lstm,cnn}` | lstm | architecture | first part |
| `--seed N` | `config.seed` (42) | `set_seed(N)` | `_s<N>` |
| `--epochs N` | `config.training.epochs` (40) | maximum epochs | no |
| `--residual` | off | predict change from last PM2.5 | `_res` |
| `--window-scale` | off | per-window scaled delta target (needs `--residual`) | `_ws` |
| `--future {none,weather}` | none | also feed the 24 h future weather block | `_fut` |
| `--future-noise X` | 0.25 | training noise on the future block | `-n<X>` after `_fut` if not 0.25 |
| `--drop groups` | "" | zero out feature groups (month, pressure, temperature, humidity, hour) | `_no-<g1>-<g2>` |
| `--demean groups` | "" | demean pressure/temperature/humidity | `_dm-<g1>-<g2>` |
| `--lr X` | `training.lr` (0.001) | Adam learning rate | `_lr<X>` if not default |
| `--dropout X` | `training.dropout` (0.1) | dropout | `_do<X>` if not default |
| `--hidden N` | `training.hidden` (64) | LSTM units / CNN channels | `_h<N>` if not default |
| `--weight-decay X` | `training.weight_decay` (0.0) | Adam L2 weight decay | `_wd<X>` if not default |
| `--scale-floor X` | 3.0 | window-scale floor (needs `--window-scale` unless 3.0) | `_fl<X>` if not default |
| `--augment` | off | training-only augmentation | `_aug` |

**Validation in `parse_args`:**
- `--window-scale` without `--residual` → error.
- `--future-noise` < 0 → error.
- An unknown `--drop` or `--demean` group → error.
- `--lr` ≤ 0, `--dropout` outside [0, 1), `--hidden` < 1 or `--weight-decay` < 0 → error.
- `--scale-floor` ≤ 0 → error.
- A floor other than 3.0 without `--window-scale` → error ("only has an effect with --window-scale").

### 6.2 How the checkpoint name is built: `make_tag`
Order: `model` + `_res` + `_ws` + `_fut[-n<x>]` + `_no-...` + `_dm-...` + `_lr<x>` + `_do<x>` + `_h<n>` + `_wd<x>` + `_fl<x>` + `_aug` + `_s<seed>`.
- The v1.1 settings appear **only when they differ from the default** (`hparam_overrides`), so every v1 name is unchanged.
- Example: `--model lstm --residual --window-scale --demean pressure,temperature,humidity --scale-floor 1.5 --weight-decay 0.0001 --hidden 32 --seed 42` → `lstm_res_ws_dm-pressure-temperature-humidity_h32_wd0.0001_fl1.5_s42`.
- Floats are printed with `:g`, so 0.0003 becomes `lr0.0003` and 5.0 becomes `fl5`.

### 6.3 Functions

| Function | Signature → returns | What |
|---|---|---|
| `build_parser` | `() -> ArgumentParser` | the flags above |
| `parse_args` | `(argv=None) -> Namespace` | parse + validate; turns `--drop`/`--demean` into lists |
| `resolve_hparams` | `(args, cfg) -> dict` | effective lr, dropout, hidden, weight_decay, scale_floor, augment |
| `hparam_overrides` | `(args, cfg) -> dict` | only the settings that differ from the defaults |
| `make_tag` | `(model, residual, window_scale, future, future_noise, drop, demean, seed, overrides=None) -> str` | file-name tag (6.2) |
| `group_has_pm_std` | `(name) -> bool` | True for v1.1 window files |
| `load_group` | `(name, drop=(), demean=()) -> 5 tensors (X, y, last_pm, pm_std or v1 pm_scale, X_future)` | loads a group and applies drop/demean |
| `group_cities` | `(cfg) -> dict` | cities per group from the `.npz` files; `heldout` is taken from config, so **train.py never opens heldout.npz** |
| `forward` | `(model, X, Xf, use_future)` | calls the model with or without future weather |
| `pm_scale_t` | `(pm_std, floor)` | `clamp(pm_std, min=floor)` |
| `augment_batch` | `(X, y, last_pm, pm_std, scaler, low, high, noise)` | section 5 |
| `batch_loss` | `(model, batch, ctx, device, train) -> loss` | augmentation (train only), future noise (train only), pm_scale, target, then pinball in model units |
| `run_epoch` | `(model, loader, ctx, device, optimizer=None) -> mean loss` | trains if an optimiser is given; gradient-norm clipping 1.0 |
| `pinball_ugm3` | `(model, loader, ctx, device) -> float` | pinball loss **in µg/m³** after decoding and sorting quantiles, averaged over all windows of the loader (pooled). Same units for every flag combination, so it can compare models. |
| `model_cfg` | `(cfg, hp) -> cfg copy` | puts the run's hidden/dropout/lr/weight_decay into the training block; saved as `arch_cfg` |
| `prepare` | `(args, cfg, device) -> ctx dict` | scaler, loaders (train shuffled, batch 128; same_val and valcity batch 512), model, Adam(lr, weight_decay); refuses floor < 3 or `--augment` on v1 window files |
| `first_batch_loss` | `(argv) -> float` | first-batch loss of a fresh seeded run (the determinism check) |
| `main` | `(argv=None)` | full training loop (6.4) |

### 6.4 Early stopping and the selection metric
1. Print the city groups and the settings. Refuse if a validation or test city appears in `train.npz` ("LEAK"), or if a `val_cities` city has no windows in `valcity.npz`.
2. For each epoch from 1 to 40:
   - train;
   - compute the loss on `same_val` (model units), plus `same_val` and `valcity` pinball in µg/m³;
   - write a row to `results/train_log_<tag>.csv` with the columns `epoch, train_loss, same_val_loss, same_val_pinball_ugm3, valcity_pinball_ugm3, selection`.
3. **Selection metric** = `valcity_pinball_ugm3`, the mean pinball loss in µg/m³ over **all** validation-city windows pooled. This is the protocol's change log of 2026-11-14. If `valcity.npz` is missing, it falls back to `same_val_loss`.
4. If the metric < best − 1e-5, save the checkpoint (best-so-far) and reset the counter. Otherwise add one to the counter, and stop when it reaches `patience` (6).

### 6.5 What is stored in a checkpoint (keys read from a shipped `.pt`)
`model`, `state_dict`, `n_features`, `residual`, `window_scale`, `future`, `n_future`, `future_noise`, `future_cols`, `future_label`, `drop`, `demean`, `seed`, `tag`, `scaler` (the full `scaler.json` content), `arch_cfg` (training block + window + quantiles), `hparams`, `scale_floor`, `augment`, `val_cities`, `selection`, `best`, `epoch`.

`evaluate.load_checkpoint` rebuilds the exact model from the checkpoint alone. This is why the app can run without `data/processed`.

**Final checkpoints (read from the files):**

| Checkpoint | best epoch | best valcity pinball (µg/m³) |
|---|---|---|
| lstm_res_ws_dm-pressure-temperature-humidity_s42 | 10 | 1.4236 |
| lstm_..._s43 | 6 | 1.3842 |
| lstm_..._s44 | 3 | 1.4354 |
| cnn_res_ws_dm-pressure-temperature-humidity_s42 | 4 | 1.4517 |
| cnn_..._s43 | 4 | 1.4435 |
| cnn_..._s44 | 2 | 1.4715 |

All six record `val_cities = [bangkok, canberra, fairbanks, santiago]` and `scale_floor = 3.0`. Several of them stopped improving within the first few epochs, as in v1 (`docs/V1_FACTS.md`, "Four of the six headline-family checkpoints were saved after epoch 1").

---

## 7. `src/ckpt_name.py`
**30 s:** prints the checkpoint path that `py -m src.train <same args>` would write, without training or loading anything. It reuses train.py's `parse_args`, `make_tag` and `hparam_overrides`, so the naming rule can never drift between Python and the PowerShell scripts.

| Function | Signature → returns | What |
|---|---|---|
| `checkpoint_for` | `(argv) -> Path` | `CHECKPOINTS / (make_tag(...) + ".pt")` |

Used by `scripts/_runlib.ps1` (`Get-CheckpointPath`), `select_final.py` and `select_tuning.py`.

---

## 8. Seeds and determinism
- `utils.set_seed(seed)` seeds Python, NumPy and torch before `prepare`, so weight initialisation and batch shuffling repeat exactly.
- Seeds: 42 for tuning; 42, 43, 44 for the final ensembles.
- **Sanity check 7** proves that the same seed gives the same first-batch loss twice.
- **Sanity check 6b** proves the models, with the new flags off, have the same parameters and outputs as the original code for the same seed.
- **Evaluation noise:** it uses `default_rng(123)` (`EVAL_NOISE_SEED`).
- **Bootstrap:** it uses `default_rng(123)`.
- **CHECK:** no `torch.use_deterministic_algorithms` call exists, so determinism is guaranteed only for the CPU path tested.

---

## Glossary for this part
- **Quantile crossing:** a predicted q10 above q50 (or q50 above q90). It is prevented by sorting.
- **Dilation:** spacing between kernel taps; dilation 8 skips 7 hours.
- **Receptive field:** how many input hours one output position can see (31).
- **Non-causal padding:** zeros added on both sides of the sequence.
- **Adam:** adaptive gradient optimiser. **Weight decay:** an L2 penalty on the weights.
- **Gradient clipping:** rescales gradients so their total norm is ≤ 1.0.
- **Patience:** epochs without improvement before stopping (6).
- **Selection metric:** the number used to choose the best epoch (`valcity_pinball_ugm3`).
- **`arch_cfg`:** the copy of the config saved in the checkpoint to rebuild the network.
- **Override:** a tuning setting different from its default; only overrides go into the file name.
