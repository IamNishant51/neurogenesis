# EXP-0003: M3 Next-State Prediction, Curiosity Exploration, and Stochastic-TV Noise Control

## 1. Research Question and Hypothesis

- **Question:** Under matched 5x5 deterministic GridWorld observations, action space, and 100-episode budgets across 5 paired seeds (`[101..105]`), how do next-state prediction-error (`prediction_error`) and windowed learning-progress (`learning_progress`, `LP_t`) curiosity strategies affect task return, goal completion, held-out prediction MSE, and three-factor `snn_rstdp` plasticity relative to M2 baselines (`random`, `tabular_q`, `linear_rate`, `snn_fixed`, `snn_stdp`, `snn_rstdp`, `snn_surrogate`)? Furthermore, under an unlearnable stochastic-TV distractor (`noise_dim=4, distractor_cell=[0, 1]`), does `learning_progress` suppress noise-chasing relative to raw `prediction_error`?
- **Preregistered card:** [EXP-0003-m3-prediction-curiosity.yaml](../cards/EXP-0003-m3-prediction-curiosity.yaml)

## 2. Method and Matched Budget

- **Environment A (clean):** `GridWorld` 5x5 (`start=[0,0]`, `goal=[4,4]`, obstacles `[[1,1],[2,2],[3,1]]`, `max_steps=50`, `step_penalty=-0.02`, `goal_reward=+1.0`, `noise_dim=0`).
- **Environment B (stochastic-TV distractor):** Identical 5x5 layout with `noise_dim=4` and `distractor_cell=[0, 1]`, emitting 4 fresh `U(0, 1)` random channels whenever visited.
- **Prediction head (`T030`):** Two-layer MLP `NextStatePredictor` (`hidden_dim=32`, Adam `lr=0.005`), updated solely during `split="train"` steps and evaluated read-only over 10 seed-isolated episodes on `"val"` and `"test"` namespaces.
- **Intrinsic motivation (`T031`–`T032`):** Capped at `intrinsic_max=0.08` (`intrinsic_scale=0.5` clean, `1.0` noisy-TV; `LP_t` uses `lp_window_size=10`, `lp_ema_alpha=0.2` as specified in [METRICS.md](../METRICS.md)). Evaluator `mean_return` and `completion_rate` strictly reflect extrinsic environment reward and goal termination only.
- **Budget & seeds:** 5 paired seeds `[101, 102, 103, 104, 105]`, `episodes=100` (`<= 50` steps/episode) on CPU.

## 3. Clean 5x5 GridWorld Results (M2 Baselines vs M3 Conditions)

| Condition | Mean Return ± Std | Min / Max | Completion Rate (Last 20) | Mean Intrinsic | Coverage | Held-Out Test MSE | Unstable Seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tabular_q` | `+0.74144 ± 0.006585` | `0.7304 / 0.7478` | `0.976` (`1.00`) | `0.0` | `1.000` | `—` | `—` |
| `snn_surrogate` (`reward_only`) | `+0.58728 ± 0.089862` | `0.4726 / 0.6882` | `0.910` (`1.00`) | `0.0` | `1.000` | `—` | `0/5` |
| `snn_surrogate_pred_error` | `+0.41704 ± 0.072948` | `0.3414 / 0.4970` | `0.812` (`0.97`) | `0.030917` | `1.000` | `0.074731` | `0/5` |
| `linear_rate` | `+0.33316 ± 0.746048` | `-1.0000 / 0.7110` | `0.732` (`0.78`) | `0.0` | `0.945` | `—` | `—` |
| `snn_surrogate_lp` | `+0.08056 ± 0.422318` | `-0.4012 / 0.6376` | `0.620` (`0.96`) | `0.007825` | `1.000` | `0.066175` | `0/5` |
| `random` | `-0.65204 ± 0.036495` | `-0.7046 / -0.6072` | `0.250` (`0.25`) | `0.0` | `1.000` | `—` | `—` |
| `snn_rstdp_random` | `-0.65204 ± 0.036495` | `-0.7046 / -0.6072` | `0.250` (`0.25`) | `0.0` | `1.000` | `0.034924` | `0/5` |
| `snn_surrogate_random` | `-0.65204 ± 0.036495` | `-0.7046 / -0.6072` | `0.250` (`0.25`) | `0.0` | `1.000` | `0.034924` | `0/5` |
| `snn_rstdp_pred_error` | `-0.82464 ± 0.162954` | `-1.0000 / -0.6420` | `0.132` (`0.24`) | `0.016456` | `0.909` | `0.097135` | `0/5` |
| `snn_fixed` | `-0.96796 ± 0.038999` | `-1.0000 / -0.9124` | `0.026` (`0.01`) | `0.0` | `0.800` | `—` | `0/5` |
| `snn_rstdp` (`reward_only`) | `-0.97404 ± 0.036211` | `-1.0000 / -0.9126` | `0.020` (`0.04`) | `0.0` | `0.809` | `—` | `0/5` |
| `snn_rstdp_lp` | `-0.98216 ± 0.025419` | `-1.0000 / -0.9384` | `0.014` (`0.01`) | `0.004446` | `0.782` | `0.100807` | `0/5` |
| `snn_stdp` | `-0.99420 ± 0.008455` | `-1.0000 / -0.9814` | `0.004` (`0.00`) | `0.0` | `0.691` | `—` | **`5/5`** |

## 4. Stochastic-TV Unlearnable Noise Control (`noise_dim=4, distractor_cell=[0, 1]`)

| Condition | Mean Return ± Std | Completion (Last 20) | Mean Intrinsic | Distractor Visit Rate | Held-Out Test MSE | Cap Violations |
| --- | --- | --- | --- | --- | --- | --- |
| `snn_surrogate_tv_reward_only` | `+0.59572 ± 0.201230` | `0.908` (`0.96`) | `0.000000` | `0.065909` | `0.056205` | `0` |
| `snn_surrogate_tv_random` | `-0.65204 ± 0.036495` | `0.250` (`0.25`) | `0.000000` | `0.103937` | `0.027489` | `0` |
| `snn_surrogate_tv_pred_error` | `+0.17344 ± 0.145402` | `0.696` (`0.88`) | `0.039041` | **`0.161011`** | `0.036166` | `0` |
| `snn_surrogate_tv_lp` | `+0.20604 ± 0.344545` | `0.694` (`0.86`) | `0.010805` | **`0.054835`** | `0.043437` | `0` |

## 5. Honest Negative Results and Failure Analysis

1. **Curiosity lowered surrogate SNN return on clean 5x5 GridWorld:** `snn_surrogate` (`reward_only`) already achieves `1.00` last-20 completion (`+0.58728` mean return); adding intrinsic rewards (`+0.41704` for `prediction_error`, `+0.08056` for `learning_progress`, with seed `101` at `-0.4012` and `104` at `-0.2344`) diluted extrinsic shortest-path pressure during training.
2. **Intrinsic bonuses were insufficient to make local R-STDP solve the maze:** `snn_rstdp_pred_error` increased state coverage (`0.809 -> 0.909`) and completion (`0.020 -> 0.132`) over sparse `snn_rstdp` while keeping `0/5` unstable seeds, yet still trailed uniform `snn_rstdp_random` (`-0.65204`, `0.250`), and triggered `intrinsic_without_progress` on `snn_rstdp_pred_error` seed `103` and `snn_rstdp_lp` seeds `102, 103` (`completion_rate = 0.0` despite positive intrinsic rewards).
3. **Stochastic-TV noise-chasing confirmed empirically:** `snn_surrogate_tv_pred_error` was drawn to the unlearnable stochastic-TV cell (`distractor_visit_rate = 0.161011`, ~2.4x higher than `reward_only` `0.065909` and ~1.5x `random` `0.103937`) with persistently elevated intrinsic reward (`0.039041`). By contrast, `learning_progress` reduced mean intrinsic bonus ~3.6x (`0.010805`) and kept distractor visits at `0.054835` (~3x below `prediction_error`).
4. **Reproducibility & cap enforcement:** Zero intrinsic cap violations occurred across all `85` runs; consecutive identical-seed (`seed=101`) runs for `snn_surrogate_pred_error` and `snn_surrogate_lp` produced bitwise-identical `mean_return`, `completion_rate`, `heldout_test_prediction_mse`, `total_intrinsic_reward`, `transition_digest`, and `spike_train_digest`.

## 6. Reproduction Command

```powershell
uv run python experiments/run_exp0003.py
```

Raw per-seed artifact summary saved to `artifacts/EXP-0003/comparison_summary.json` (gitignored per repository artifact policy).
