# EXP-0005: M5 Meta-Plasticity and Cross-Task / Cross-Environment Transfer

## Research Question and Hypothesis

Carrying forward `EXP-0004` (where `reservoir + task_balanced` replay helped `linear_rate`, hurt `tabular_q` through 6D observation aliasing across changing goals, and failed to rescue sparse-reward `snn_rstdp`), we test whether a slow-timescale bounded `MetaController` adjusting only whitelisted hyperparameters (`learning_rate`, `replay_steps`, and for `snn_rstdp` `eligibility_lr` and `tau_e_ms`) improves retention, forgetting, or transfer relative to a **frozen incumbent** under matched budgets (`30` episodes/phase, `5` held-out test eval episodes/task, `capacity = 450` reservoir/task-balanced memory, `5` seeds `[101, 102, 103, 104, 105]`, `experiments/cards/EXP-0005-m5-meta-transfer.yaml`).

We preregistered honest uncertainty about whether a simple slow coordinate hill-climber with regression rollback over 30-episode phases would outperform a tuned frozen incumbent, expected `snn_rstdp` to remain weak under sparse rewards, and tested cross-environment transfer from a `4x4` procedural training curriculum to `5x5` held-out procedural test tasks.

## Task Suites, Diversity, and Split Isolation

- **Fixed M4 sequence (`fixed_m4`, 3 tasks, `5x5`):** `task_a_southeast`, `task_b_northeast`, `task_c_center_wall` (`unique_layout_ratio = 1.0`, difficulty mean `0.6580 ± 0.1832`, range `[0.5522, 0.8696]`, `d* = 8.0`).
- **Held-out generated 5x5 sequence (`heldout_generated`, 3 tasks, `split="test"` namespace `base_seed = 9000`):**
  1. `proc_test_2933489096_0`: `start=(0,2)`, `goal=(4,2)`, `obstacles=((0,0),(1,1),(3,3),(4,1))`, `d*=4`, `difficulty=0.3196`
  2. `proc_test_880562017_1`: `start=(4,3)`, `goal=(1,0)`, `obstacles=((1,3),(3,2))`, `d*=6`, `difficulty=0.4098`
  3. `proc_test_492325880_2`: `start=(0,3)`, `goal=(3,2)`, `obstacles=((1,4),(4,3))`, `d*=4`, `difficulty=0.2848`
  (`unique_layout_ratio = 1.0`, `unique_starts = 3`, `unique_goals = 3`, difficulty mean `0.3380 ± 0.0645`, `d*` mean `4.67 ± 1.15`).
- **Cross-environment curriculum -> held-out (`cross_env_4x4_to_5x5`, 6 tasks):** 3 procedural `4x4` `split="train"` tasks (`base_seed = 5000`, `max_steps = 40`, `unique_layout_ratio = 1.0`, difficulty mean `0.3905 ± 0.0833`, `d*` mean `4.0 ± 1.0`: `proc_train_2175373992_0`, `proc_train_4116049280_1`, `proc_train_1554751591_2`) followed by the 3 `heldout_generated` `5x5` tasks. `verify_no_task_leakage` verified disjoint seeds, IDs, and canonical layouts across all training and held-out suites.
- **Meta-controller configuration:** `update_interval_episodes = 5`, `regression_tolerance = 0.02`; `split="test"` is strictly blocked from `MetaController`.

## Results Across 5 Seeds (Mean ± Std; Held-Out `split="test"` Evaluation)

### Suite 1: `fixed_m4`

| Condition | Final Return ($\overline{R}_3$) | Completion ($\overline{C}_3$) | Forgetting ($\overline{F}$) | Transfer vs Scratch ($\overline{T}^{\text{scratch}}$) | Zero-Shot ($FT^{(0)}$) | Meta Chg / RB | Replay Steps | Env Steps | Wall Clock (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_reference` | -0.7285 ± 0.1546 | 0.200 ± 0.115 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0 / 0.0 | 0.0 | 4265.6 | 0.06 |
| `linear_rate_frozen` | -0.3099 ± 0.4799 | 0.387 ± 0.264 | 0.4728 ± 0.7759 | -0.0708 ± 0.6907 | 0.0000 ± 0.0000 | 0.0 / 0.0 | 2452.4 | 2452.4 | 0.30 |
| `linear_rate_meta` | **-0.1459 ± 0.5497** | **0.467 ± 0.298** | 1.0736 ± 0.4429 | **0.6872 ± 0.3918** | 0.0000 ± 0.0000 | 18.0 / 6.2 | 1914.4 | 2016.4 | 0.19 |
| `snn_surrogate_frozen` | -0.4203 ± 0.4569 | 0.373 ± 0.269 | 0.9044 ± 0.7722 | 0.3396 ± 0.7864 | 0.0000 ± 0.0000 | 0.0 / 0.0 | 2294.4 | 2294.4 | 76.77 |
| `snn_surrogate_meta` | -0.3595 ± 0.4451 | 0.373 ± 0.243 | 0.6336 ± 0.7170 | 0.2216 ± 0.6948 | 0.1588 ± 0.3551 | 18.0 / 7.4 | 3865.2 | 2598.6 | 98.39 |
| `snn_rstdp_frozen` | -0.8915 ± 0.1602 | 0.080 ± 0.119 | 0.4848 ± 0.4899 | 0.0724 ± 0.1619 | 0.0220 ± 0.0492 | 0.0 / 0.0 | 4105.8 | 4105.8 | 73.33 |
| `snn_rstdp_meta` | -0.8691 ± 0.1373 | 0.107 ± 0.112 | 0.0428 ± 0.2971 | -0.1228 ± 0.2746 | 0.0212 ± 0.0474 | 18.0 / 5.2 | 4531.6 | 4137.0 | 87.55 |

### Suite 2: `heldout_generated` (`5x5` Unseen Procedural Layouts)

| Condition | Final Return ($\overline{R}_3$) | Completion ($\overline{C}_3$) | Forgetting ($\overline{F}$) | Transfer vs Scratch ($\overline{T}^{\text{scratch}}$) | Zero-Shot ($FT^{(0)}$) | Meta Chg / RB | Replay Steps | Env Steps | Wall Clock (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_reference` | -0.1000 ± 0.2121 | **0.587 ± 0.128** | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0 / 0.0 | 0.0 | 3498.0 | 0.05 |
| `linear_rate_frozen` | **-0.0205 ± 0.5516** | 0.507 ± 0.285 | -0.0316 ± 0.3357 | -0.9308 ± 0.4162 | 0.2472 ± 0.3323 | 0.0 / 0.0 | 2529.4 | 2529.4 | 0.47 |
| `linear_rate_meta` | -0.0205 ± 0.5516 | 0.507 ± 0.285 | 0.2240 ± 0.6844 | -0.7592 ± 0.4245 | 0.0300 ± 0.1485 | 18.0 / 5.8 | 3723.8 | 2381.4 | 0.50 |
| `snn_surrogate_frozen` | -0.7336 ± 0.3211 | 0.147 ± 0.179 | 1.4416 ± 0.4246 | -0.3588 ± 0.4905 | 0.0676 ± 0.2113 | 0.0 / 0.0 | 2253.6 | 2253.6 | 68.16 |
| `snn_surrogate_meta` | -0.3531 ± 0.6052 | 0.347 ± 0.321 | 1.2152 ± 0.4691 | -0.2672 ± 0.2787 | -0.0152 ± 0.1083 | 18.0 / 8.2 | 2864.4 | 2408.4 | 80.76 |
| `snn_rstdp_frozen` | -0.5979 ± 0.4577 | 0.240 ± 0.277 | 0.0952 ± 0.1852 | 0.1648 ± 0.2284 | 0.2416 ± 0.3496 | 0.0 / 0.0 | 3882.4 | 3882.4 | 85.62 |
| `snn_rstdp_meta` | -0.8693 ± 0.0856 | 0.080 ± 0.056 | 0.2760 ± 0.3202 | -0.1048 ± 0.2137 | 0.1024 ± 0.2016 | 18.0 / 4.0 | 4680.2 | 4024.0 | 96.03 |

### Suite 3: `cross_env_4x4_to_5x5` (Metrics Reported Over Held-Out `5x5` Tasks 3–5)

| Condition | 5x5 Final Return | 5x5 Completion | 5x5 Forgetting | 5x5 Transfer vs Scratch | Post-4x4 Zero-Shot ($R_{3,j}-R_{0,j}$) | Meta Chg / RB | Replay Steps (6 phases) | Env Steps (6 phases) | Wall Clock (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `linear_rate_frozen` | -0.4011 ± 0.5886 | 0.333 ± 0.320 | 0.3076 ± 0.7885 | -0.8152 ± 0.4882 | **0.4112 ± 0.1201** | 0.0 / 0.0 | 4728.8 | 4728.8 | 0.64 |
| `linear_rate_meta` | -0.6459 ± 0.4562 | 0.200 ± 0.231 | 0.5536 ± 0.8516 | -0.9840 ± 0.3072 | 0.2293 ± 0.2254 | 36.0 / 13.2 | 5635.2 | 4379.8 | 1.09 |
| `snn_surrogate_frozen` | -0.6880 ± 0.4059 | 0.187 ± 0.223 | 0.7112 ± 0.7751 | -0.6568 ± 0.3183 | 0.2056 ± 0.3812 | 0.0 / 0.0 | 4093.8 | 4093.8 | 131.13 |
| `snn_surrogate_meta` | **-0.3227 ± 0.4458** | **0.360 ± 0.234** | **-0.0024 ± 0.8744** | -1.0496 ± 0.8223 | 0.2229 ± 0.4542 | 36.0 / 16.0 | 4960.2 | 4575.0 | 161.96 |
| `snn_rstdp_frozen` | -0.8755 ± 0.2183 | 0.067 ± 0.115 | 0.1176 ± 0.5044 | -0.0368 ± 0.1599 | 0.0229 ± 0.1649 | 0.0 / 0.0 | 7146.0 | 7146.0 | 155.54 |
| `snn_rstdp_meta` | -0.6237 ± 0.5179 | 0.227 ± 0.311 | 0.0348 ± 0.0778 | 0.0219 ± 0.2850 | -0.0221 ± 0.3433 | 36.0 / 14.0 | 5064.8 | 6827.8 | 134.60 |

## Meta-Change Log Summary Across All 5 Seeds

Every `meta` condition updated strictly at 5-episode intervals (`18` changes in 3-task suites, `36` in 6-task `cross_env_4x4_to_5x5`) and stayed strictly within whitelisted bounds:
- `fixed_m4/linear_rate_meta`: `59` steps / `31` rollbacks (`learning_rate`: `47`, `replay_steps`: `43`)
- `fixed_m4/snn_surrogate_meta`: `53` steps / `37` rollbacks (`learning_rate`: `47`, `replay_steps`: `43`)
- `fixed_m4/snn_rstdp_meta`: `64` steps / `26` rollbacks (`eligibility_lr`: `31`, `tau_e_ms`: `29`, `replay_steps`: `30`)
- `heldout_generated/linear_rate_meta`: `61` steps / `29` rollbacks (`learning_rate`: `47`, `replay_steps`: `43`)
- `heldout_generated/snn_surrogate_meta`: `49` steps / `41` rollbacks (`learning_rate`: `45`, `replay_steps`: `45`)
- `heldout_generated/snn_rstdp_meta`: `70` steps / `20` rollbacks (`eligibility_lr`: `32`, `tau_e_ms`: `30`, `replay_steps`: `28`)
- `cross_env_4x4_to_5x5/linear_rate_meta`: `114` steps / `66` rollbacks (`learning_rate`: `91`, `replay_steps`: `89`)
- `cross_env_4x4_to_5x5/snn_surrogate_meta`: `100` steps / `80` rollbacks (`learning_rate`: `91`, `replay_steps`: `89`)
- `cross_env_4x4_to_5x5/snn_rstdp_meta`: `110` steps / `70` rollbacks (`eligibility_lr`: `63`, `tau_e_ms`: `59`, `replay_steps`: `58`)

## Repeatability Verification (Seed = 101, Two Consecutive Runs)

- `fixed_m4/linear_rate_meta`: `average_final_return = -1.0`, `mean_forgetting = 1.856`, `meta_change_count = 18`, `transition_digest = 0ff517f98f7e7a3ede8a69500005ab59fc2142404c684e6623fadb1b17fb964e`, identical metrics and identical 18-entry `meta_change_log` across Run A and Run B (`identical = true`).
- `heldout_generated/snn_surrogate_meta`: `average_final_return = -1.0`, `mean_forgetting = 1.914`, `meta_change_count = 18`, `transition_digest = 2fc0a89b799b33d842fc2ce6ea9e8414bb35ab2473a2a98b760e55daa7c5e74e`, identical metrics and identical 18-entry `meta_change_log` across Run A and Run B (`identical = true`).

## Honest Negative Results and Interpretation

1. **The meta-controller does not reliably beat the frozen incumbent:** Gains were inconsistent across suites and learners, with high seed-to-seed variance (`std` up to `0.6052`). On `fixed_m4`, `linear_rate_meta` raised final return (`-0.3099 -> -0.1459`) and transfer vs scratch (`-0.0708 -> +0.6872`) but doubled forgetting (`0.4728 -> 1.0736`). On `cross_env_4x4_to_5x5`, `linear_rate_meta` performed worse than `linear_rate_frozen` (`-0.6459` vs `-0.4011`). On `snn_surrogate`, `meta` improved final return on `heldout_generated` (`-0.7336 -> -0.3531`) and `cross_env_4x4_to_5x5` (`-0.6880 -> -0.3227`), but still incurred negative transfer vs scratch (`-0.2672` and `-1.0496`) and higher compute cost (`68.16s -> 80.76s` and `131.13s -> 161.96s`).
2. **No learner beat the `random_reference` completion floor on `heldout_generated`:** Because randomly sampled `5x5` tasks with `d* = 4..6` are often solved by chance within 50 steps (`random_reference` completion `0.587`, return `-0.1000`), sequential forgetting and 6D state aliasing caused all continual learners to finish at or below random completion (`0.080–0.507`).
3. **Meta-plasticity did not rescue `snn_rstdp`:** Adapting `eligibility_lr`, `tau_e_ms`, and `replay_steps` left `snn_rstdp_meta` at `0.080–0.227` completion across all three suites, confirming `EXP-0004`'s negative finding that sparse-reward local R-STDP cannot solve these multi-step mazes without richer credit assignment or reward shaping.
4. **High rollback rates on phase switches:** `MetaController` updates triggered `22%–45%` rollbacks because task transitions changed episode return baselines every 30 episodes, causing the 5-episode window to treat new-task difficulty drops as hyperparameter regressions.

## Limitations and Non-Claims

- Observations remain 6D `(x_norm, y_norm, blocked_*)` without task identifiers, so cross-task aliasing still limits both frozen and meta-adapted learners.
- `MetaController` uses deterministic coordinate stepping over `split="train"` episode returns rather than separate validation rollouts or gradient-based meta-learning; more sophisticated meta-learners are untested.
- No external datasets were used (`AGENTS.md` / `TASKS.md` M6 boundary).

## Provenance and Reproduction

- Card: `experiments/cards/EXP-0005-m5-meta-transfer.yaml`
- Summary JSON (local artifact output): `artifacts/EXP-0005/comparison_summary.json`
- Reproduction command: `uv run python experiments/run_exp0005.py`
