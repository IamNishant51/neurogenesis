# EXP-0002: M2 Local Plasticity vs Fixed Control and M1 Baselines

- **Card:** [EXP-0002-m2-plasticity-comparison.yaml](../cards/EXP-0002-m2-plasticity-comparison.yaml)
- **Reproduction command:** `uv run python experiments/run_exp0002.py`
- **Seeds:** `[101, 102, 103, 104, 105]` (5 paired seeds, `episodes = 100`, `split = train`, `GridWorld 5x5`)
- **Generated artifact summary:** `artifacts/EXP-0002/comparison_summary.json` (untracked per `.gitignore`)

## Summary Table (`OBSERVED`, 5 seeds each)

| Learner | Plasticity | Mean Return (mean ± std) | Min / Max Return | Completion Rate (mean ± std) | Last-20 Completion | Unstable Seeds | Mean Wall Time (s) |
|---|---|---|---|---|---|---|---|
| `tabular_q` | table TD(0) | `+0.74144 ± 0.006585` | `+0.7304 / +0.7478` | `0.976 ± 0.005477` | `1.00` | `n/a` | `0.1035` |
| `snn_surrogate` | BPTT surrogate | `+0.58728 ± 0.089862` | `+0.4726 / +0.6882` | `0.910 ± 0.040000` | `1.00` | `[]` | `6.1544` |
| `linear_rate` | SGD TD(0) | `+0.33316 ± 0.746048` | `-1.0000 / +0.7110` | `0.732 ± 0.409597` | `0.78` | `n/a` | `0.1199` |
| `random` | none | `-0.65204 ± 0.036495` | `-0.7046 / -0.6072` | `0.250 ± 0.027386` | `0.25` | `n/a` | `0.3651` |
| `snn_fixed` | `fixed` (frozen) | `-0.96796 ± 0.038999` | `-1.0000 / -0.9124` | `0.026 ± 0.032094` | `0.01` | `[]` | `7.7154` |
| `snn_rstdp` | `rstdp` (3-factor) | `-0.97404 ± 0.036211` | `-1.0000 / -0.9126` | `0.020 ± 0.029155` | `0.04` | `[]` | `10.4152` |
| `snn_stdp` | `stdp` (2-factor) | `-0.99420 ± 0.008455` | `-1.0000 / -0.9814` | `0.004 ± 0.005477` | `0.00` | `[101, 102, 103, 104, 105]` | `10.2808` |

## Per-Seed Raw Outcomes (`OBSERVED`)

- **`snn_fixed`**: `101: -0.9424 (0.05)`, `102: -1.0000 (0.00)`, `103: -1.0000 (0.00)`, `104: -0.9124 (0.07)`, `105: -0.9850 (0.01)` (`0/5` unstable, L2 growth ratio `1.0x`, `mean_update_norm = 0.0`)
- **`snn_stdp`**: `101: -1.0000 (0.00)`, `102: -0.9814 (0.01)`, `103: -0.9896 (0.01)`, `104: -1.0000 (0.00)`, `105: -1.0000 (0.00)` (**`5/5` unstable** via `weight_norm_runaway = true`, final total weight L2 `25.254`–`27.672`, growth ratio `4.400x`–`4.961x`)
- **`snn_rstdp`**: `101: -0.9726 (0.02)`, `102: -1.0000 (0.00)`, `103: -1.0000 (0.00)`, `104: -0.9126 (0.07, last20=0.20)`, `105: -0.9850 (0.01)` (`0/5` unstable, final total weight L2 `5.588`–`6.473`, growth ratio `1.039x`–`1.155x`)
- **`snn_surrogate`**: `101: +0.6882 (0.96)`, `102: +0.5410 (0.90)`, `103: +0.6674 (0.94)`, `104: +0.5672 (0.89)`, `105: +0.4726 (0.86)` (`0/5` unstable, final total weight L2 `8.709`–`9.577`, growth ratio `1.517x`–`1.709x`)

## Stability Diagnostics (`OBSERVED`)

- **`snn_fixed`**: firing rate avg `32.2915 Hz`, sparsity `0.967709`, final L2 avg `5.543018` (`1.0x`), `0/5` unstable.
- **`snn_stdp`**: firing rate avg `22.7831 Hz`, sparsity `0.977217`, final L2 avg `26.392409` (`4.764887x`), **`5/5` unstable** (`final_weight_l2 > 20.0` cap on all 5 seeds; `all_units_silent = false`, `exploding_activity = false`).
- **`snn_rstdp`**: firing rate avg `36.8255 Hz`, sparsity `0.963175`, final L2 avg `5.919408` (`1.06765x`), `0/5` unstable.
- **`snn_surrogate`**: firing rate avg `19.938 Hz`, sparsity `0.980062`, final L2 avg `9.075625` (`1.638394x`), `0/5` unstable.

## Honest Findings & Negative Results

1. **Neither local plasticity strategy improved over `snn_fixed` within 100 episodes on 5x5 GridWorld:**
   - `snn_stdp` scored `-0.99420` (`-0.02624` worse than `snn_fixed`'s `-0.96796`, paired delta) and `0.4%` goal completion. Because additive two-factor pair STDP lacks reward feedback or row-norm stabilization (`row_l2_max = None`), it amplified initial correlations regardless of task success, causing `weight_norm_runaway` on all 5 seeds (`5/5` unstable) and failing all 5 seeds.
   - `snn_rstdp` stayed completely stable (`0/5` unstable, L2 growth `1.068x`) thanks to zero updates on zero RPE and bounded eligibility updates, yet scored `-0.97404` (`-0.00608` vs `snn_fixed`'s `-0.96796`), `2.0%` overall completion (`4.0%` last-20 vs `1.0%` on `snn_fixed`), and lost cleanly to `random` (`-0.65204`), `linear_rate` (`+0.33316`), `snn_surrogate` (`+0.58728`), and `tabular_q` (`+0.74144`).
2. **Mechanistic reason observed in logs (`DERIVED`):** With frozen initial random weights reaching the sparse `+1.0` goal in only `0–7%` of episodes, nearly all steps produce small `-0.02` step RPEs (`mean_update_norm = 0.000626–0.001457`), while `post_spike_fraction = 0.5` splits hidden spikes before and after the action-spike tick so causal/anti-causal timing partially cancels in `e_ij` before rare positive goal rewards arrive.
3. **Control & repeatability gates passed:** `snn_fixed` verified zero weight updates (`0.0` delta), stability checks caught real weight-norm runaway on `snn_stdp`, and `snn_stdp`/`snn_rstdp` reproduced bitwise-identical spike trains and weight trajectories across runs.

## Repeatability Verification (`OBSERVED`, `seed = 101`)

- **`snn_stdp`**: `run_a_spike_digest == run_b_spike_digest == b72a1a9798c94c43847c42dfa4850272daf04b31cd5a07dedd0c3f1165ae42eb`; `identical_transitions: true`, `identical_mean_return: true`, `identical_weights: true`.
- **`snn_rstdp`**: `run_a_spike_digest == run_b_spike_digest == 4be3c01b9025a15842e21d6e2b19f5f1864242dd57d3026ed653af18b35f4eb8`; `identical_transitions: true`, `identical_mean_return: true`, `identical_weights: true`.

## Limitations and Non-Claims

- Single synthetic 5x5 deterministic GridWorld (`split=train`, 100 episodes); no hyperparameter tuning was performed on val/test splits (`EXPERIMENT_PROTOCOL.md` §2).
- `snn_stdp` / `snn_rstdp` failures show default online two-factor STDP and single-tick midpoint R-STDP are insufficient to solve sparse-reward GridWorld in 100 episodes without exploration/prediction (M3), homeostatic/normalization tuning, or episodic replay (M4).
- No biological fidelity claim is made; all rules here are computational M2 candidates under `LEARNING_RULES.md` §2–§3.
