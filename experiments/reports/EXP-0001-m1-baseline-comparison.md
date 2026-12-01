# EXP-0001: M1 LIF SNN vs M0 Non-Spiking Baselines

- **Card:** [EXP-0001-m1-snn-baseline.yaml](../cards/EXP-0001-m1-snn-baseline.yaml)
- **Reproduction command:** `uv run python experiments/run_exp0001.py`
- **Seeds:** `[101, 102, 103, 104, 105]` (5 paired seeds, `episodes = 100`, `split = train`, `GridWorld 5x5`)
- **Generated artifact summary:** `artifacts/EXP-0001/comparison_summary.json` (untracked per `.gitignore`)

## Summary Table (`OBSERVED`, 5 seeds each)

| Learner | Params | Mean Return (mean ± std) | Min / Max Return | Completion Rate (mean ± std) | Last-20 Completion | Non-Converged Seeds (<0.5 last-20) | Mean Wall Time (s) |
|---|---|---|---|---|---|---|---|
| `tabular_q` | state-key table | `+0.74144 ± 0.006585` | `+0.7304 / +0.7478` | `0.976 ± 0.005477` | `1.00` | `[]` | `0.1008` |
| `snn_surrogate` | `356` | `+0.58728 ± 0.089862` | `+0.4726 / +0.6882` | `0.910 ± 0.040000` | `1.00` | `[]` | `6.1033` |
| `linear_rate` | `28` | `+0.33316 ± 0.746048` | `-1.0000 / +0.7110` | `0.732 ± 0.409597` | `0.78` | `[104]` | `0.1311` |
| `random` | `0` | `-0.65204 ± 0.036495` | `-0.7046 / -0.6072` | `0.250 ± 0.027386` | `0.25` | `[101, 102, 103, 104, 105]` | `0.3798` |
| `snn_fixed` | `356` (frozen) | `-0.96796 ± 0.038999` | `-1.0000 / -0.9124` | `0.026 ± 0.032094` | `0.01` | `[101, 102, 103, 104, 105]` | `7.5650` |

## Per-Seed Raw Outcomes (`OBSERVED`)

- **`tabular_q`**: `101: +0.7304 (0.97)`, `102: +0.7422 (0.98)`, `103: +0.7478 (0.98)`, `104: +0.7446 (0.98)`, `105: +0.7422 (0.97)`
- **`snn_surrogate`**: `101: +0.6882 (0.96)`, `102: +0.5410 (0.90)`, `103: +0.6674 (0.94)`, `104: +0.5672 (0.89)`, `105: +0.4726 (0.86)`
- **`linear_rate`**: `101: +0.6154 (0.89)`, `102: +0.6766 (0.92)`, `103: +0.7110 (0.94)`, **`104: -1.0000 (0.00)`**, `105: +0.6628 (0.91)`
- **`random`**: `101: -0.6364 (0.27)`, `102: -0.6678 (0.24)`, `103: -0.7046 (0.21)`, `104: -0.6442 (0.25)`, `105: -0.6072 (0.28)`
- **`snn_fixed`**: `101: -0.9424 (0.05)`, `102: -1.0000 (0.00)`, `103: -1.0000 (0.00)`, `104: -0.9124 (0.07)`, `105: -0.9850 (0.01)`

## SNN Neural Activity Diagnostics (`OBSERVED`)

- **`snn_surrogate` (5-seed average):** firing rate `19.938 Hz`, spike sparsity `0.980062`, silent unit fraction `0.0125` (seed `102`: `0.03125`, seed `103`: `0.03125`, seeds `101/104/105`: `0.0`), `0/5` exploding-activity runs, final total weight L2 norm `8.708946`–`9.576716`.
- **`snn_fixed` (5-seed average):** firing rate `32.2915 Hz`, spike sparsity `0.967709`, silent unit fraction `0.0875`, `0/5` exploding-activity runs.

## Paired Findings, Losses, and Honest Failures

1. **`snn_surrogate` loses to `tabular_q`:** across all 5 paired seeds, `snn_surrogate` achieves lower mean return (`+0.58728` vs `+0.74144`, paired mean delta `-0.15416`), lower overall completion rate (`0.910` vs `0.976`), and ~60.5x slower CPU wall-clock time (`6.1033 s` vs `0.1008 s`).
2. **`snn_surrogate` vs `linear_rate`:** `snn_surrogate` had higher 5-seed mean return (`+0.58728` vs `+0.33316`) solely because `linear_rate` failed completely on `seed=104` (`-1.0000`, `0%` completion, trapped greedy action against boundary/obstacle). On the 4 seeds where `linear_rate` converged (`101`, `102`, `103`, `105`), `linear_rate` outperformed `snn_surrogate` on 3 of 4 seeds (`102`, `103`, `105`), with faster convergence (`12.39`–`14.62` mean steps vs `14.55`–`20.23`) and ~46.5x lower runtime.
3. **`snn_fixed` fails completely and performs below `random`:** freezing weights at initialization (`-0.96796`, `2.6%` completion) underperforms uniform `random` (`-0.65204`, `25.0%` completion) because `epsilon=0.1` commits 90% of steps to deterministic greedy action loops induced by untrained initial weights.

## Repeatability Verification (`OBSERVED`)

Two consecutive `snn_surrogate` runs on `seed=101` (`repeat-check-a`, `repeat-check-b`):
- `spike_train_digest`: `20caba276081349a23e3e0eaad6cb7452e7800fd535d4be040296f55cbda78b4` (identical)
- `identical_transitions`: `true`
- `identical_mean_return`: `true`

## Limitations and Non-Claims

- Synthetic 5x5 GridWorld only; small 100-episode horizon; single fixed layout (`split=train`, no held-out layout transfer test in M1).
- Parameter counts and optimizers are not identical across families (`tabular_q` discrete lookup lr=`0.25`, `linear_rate` 28-param SGD lr=`0.1`, `snn_surrogate` 356-param Adam lr=`0.01`).
- Forward-Euler LIF surrogate-gradient TD(0) is a standard artificial SNN training baseline, not biological learning and not local plasticity (deferred to M2).
