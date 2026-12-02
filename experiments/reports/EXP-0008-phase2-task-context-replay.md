# EXP-0008: Phase 2 Task-IL Task-Context Separation for Continual Replay

> **Preregistered Verdict (`OBSERVED`):** **Hypothesis `H3b` is REJECTED (mixed/negative overall) under the preregistered `EXP-0008` decision criteria.** Under strict **Task-IL** (`task_id`-conditioned) sequential evaluation, explicit `onehot_input` context eliminated `tabular_q`'s `EXP-0004` replay collapse (`-0.4392` / `0.320` -> `+0.8403` / `1.000`, `mean_forgetting = 0.0000`), **but neither `onehot_input` nor modular `task_head` rescued parametric continual replay on `snn_surrogate` or `linear_rate`.** `snn_surrogate` with context-separated `reservoir+task_balanced` replay reached only `0.360` (`onehot`) and `0.453` (`task_head`) mean final completion — well below the `>= 0.70` preregistered gate — and worsened `mean_forgetting` relative to `snn_surrogate_task_head_no_memory` (`0.3428 -> 0.4664`).

---

## 1. Research Question, Paradigm Scope, and Hypothesis

- **Card:** [EXP-0008-phase2-task-context-replay.yaml](../cards/EXP-0008-phase2-task-context-replay.yaml) (`status: complete`, approved by `IamNishant51` on `2026-12-02`)
- **Paradigm Disclosure (Task-IL vs Domain-IL):** Every conditioned learner (`onehot_input` or `task_head`) receives **only the opaque discrete `task_id` index** (`0, 1, 2`) at training and held-out test phase boundaries (**Task-Incremental Learning / Task-IL**). Goal coordinates, obstacles, shortest paths, and test labels are never exposed. These results **do not** constitute un-cued **Domain-IL** or zero-shot unseen-task transfer.
- **Preregistered Question & Hypothesis (`H3b`):** Under the `EXP-0004` 3-task `5x5` sequential `GridWorld` protocol (`35` episodes/phase, `capacity = 450`, `replay_steps = 1`, `seeds = [101..105]`), test whether explicit `onehot_input` or per-task `task_head` separation eliminates the `EXP-0004` aliasing collapse in `tabular_q` and enables `linear_rate` / `snn_surrogate` + `reservoir + task_balanced` replay to meet `average_final_completion >= 0.70` and lower `mean_forgetting` by `>= 0.40` vs both context-free replay and context-separated `no_memory` controls.

---

## 2. Task Sequence, Matched Budgets, and Leakage Controls

- **Tasks (`6D` raw `GridWorld` observations, `4` discrete actions):**
  1. `task_a_southeast`: `start=(0,0)`, `goal=(4,4)`, `obstacles=((1,1),(2,2),(3,1))` (`task_index=0`)
  2. `task_b_northeast`: `start=(0,4)`, `goal=(4,0)`, `obstacles=((1,3),(2,2),(3,3))` (`task_index=1`)
  3. `task_c_center_wall`: `start=(0,2)`, `goal=(4,2)`, `obstacles=((2,0),(2,1),(2,2),(2,3))` (`task_index=2`)
- **Budgets & Parameter Disclosure:** `35` train episodes/phase (`5` held-out `split="test"` probes/task after Phases 0..3 with updates/writes/RNG drift disabled), `EpisodicMemory` (`schema_version=2`, `capacity=450`, `split="train"` only, raw 6D observations stored with `record.task_id`), `replay_steps=1` when enabled, CPU single-threaded (`torch.set_num_threads(1)` across 5 seed workers).
  - Exact parameter counts logged per condition: `random` (`0`), `linear_rate` (`28` none / `40` onehot / `84` task_head), `snn_fixed` (`356`), `snn_surrogate` (`356` none / `452` onehot / `620` task_head), `tabular_q` (`168.8–236.0` active table entries across runs).
- **No External Data:** Zero Allen Cell Types (`M6`) data used (`data_needs: None`).
- **Compute Budget Note (`OBSERVED`):** Full 18-condition × 5-seed batch plus 2 seed-101 repeatability runs finished in `1281.221 s`, exceeding the preregistered `1200 s` soft wall-clock ceiling by `81.221 s` (`+6.77%`) with zero crashes or NaNs. No runs were excluded.

---

## 3. Results Across 5 Seeds (`OBSERVED`; Mean ± Std on Held-Out `split="test"`)

| Condition | Context | Params | Final Return ($\overline{R}_3$) | Completion ($\overline{C}_3$) | Forgetting ($\overline{F}$) | Transfer vs Scratch ($\overline{T}^{\text{scratch}}$) | Replay Steps | Wall Clock (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_no_memory` | `none` | 0.0 | -0.7285 ± 0.1546 | 0.200 ± 0.115 | 0.0000 ± 0.000 | 0.0000 ± 0.000 | 0.0 | 0.11 |
| `snn_fixed_no_memory` | `none` | 356.0 | -0.7600 ± 0.2550 | 0.147 ± 0.152 | 0.0000 ± 0.000 | 0.0000 ± 0.000 | 0.0 | 38.31 |
| `tabular_q_none_no_memory` | `none` | 168.8 | +0.4765 ± 0.3250 | 0.813 ± 0.173 | 0.4948 ± 0.453 | -0.0064 ± 0.151 | 0.0 | 0.31 |
| `tabular_q_none_replay_reservoir_balanced` | `none` | 170.4 | -0.4392 ± 0.3347 | 0.320 ± 0.197 | 0.8120 ± 0.180 | -1.1060 ± 0.403 | 3420.0 | 0.53 |
| `tabular_q_onehot_no_memory` | `onehot_input` | 234.4 | +0.8389 ± 0.0129 | **1.000 ± 0.000** | **0.0000 ± 0.000** | +0.0424 ± 0.095 | 0.0 | 0.16 |
| `tabular_q_onehot_replay_reservoir_balanced` | `onehot_input` | 236.0 | **+0.8403 ± 0.0097** | **1.000 ± 0.000** | **0.0000 ± 0.000** | +0.0012 ± 0.014 | 1787.8 | 0.35 |
| `linear_rate_none_no_memory` | `none` | 28.0 | -0.4968 ± 0.5172 | 0.280 ± 0.284 | 0.8912 ± 0.660 | -0.0744 ± 0.760 | 0.0 | 0.27 |
| `linear_rate_none_replay_reservoir_balanced` | `none` | 28.0 | -0.1293 ± 0.5581 | 0.480 ± 0.311 | 0.5288 ± 0.544 | +0.3700 ± 0.939 | 2986.6 | 0.54 |
| `linear_rate_onehot_no_memory` | `onehot_input` | 40.0 | -0.3189 ± 0.2388 | 0.387 ± 0.159 | 0.7392 ± 1.009 | +0.2824 ± 0.387 | 0.0 | 0.27 |
| `linear_rate_onehot_replay_reservoir_balanced` | `onehot_input` | 40.0 | -0.1779 ± 0.7234 | 0.453 ± 0.387 | 1.0840 ± 0.787 | +0.6384 ± 0.304 | 1765.2 | 0.58 |
| `linear_rate_task_head_no_memory` | `task_head` | 84.0 | +0.0525 ± 0.2661 | **0.573 ± 0.146** | **0.0000 ± 0.000** | +0.0028 ± 0.006 | 0.0 | 0.23 |
| `linear_rate_task_head_replay_reservoir_balanced` | `task_head` | 84.0 | -0.2173 ± 0.3392 | 0.453 ± 0.185 | 0.6284 ± 0.481 | -0.0004 ± 0.001 | 2701.6 | 0.66 |
| `snn_surrogate_none_no_memory` | `none` | 356.0 | -0.4547 ± 0.7390 | 0.307 ± 0.404 | 0.7408 ± 1.290 | +0.0756 ± 0.411 | 0.0 | 49.52 |
| `snn_surrogate_none_replay_reservoir_balanced` | `none` | 356.0 | -0.4467 ± 0.6549 | 0.333 ± 0.377 | 1.0492 ± 0.569 | +0.2700 ± 0.846 | 2804.4 | 78.24 |
| `snn_surrogate_onehot_no_memory` | `onehot_input` | 452.0 | **-0.1771 ± 0.2703** | **0.480 ± 0.173** | 0.7040 ± 0.424 | +0.1096 ± 0.666 | 0.0 | 51.30 |
| `snn_surrogate_onehot_replay_reservoir_balanced` | `onehot_input` | 452.0 | -0.3936 ± 0.6407 | 0.360 ± 0.335 | 0.6752 ± 0.730 | -0.0800 ± 0.435 | 2965.2 | 84.20 |
| `snn_surrogate_task_head_no_memory` | `task_head` | 620.0 | -0.2483 ± 0.4754 | 0.413 ± 0.260 | **0.3428 ± 0.465** | -0.2540 ± 0.384 | 0.0 | 53.14 |
| `snn_surrogate_task_head_replay_reservoir_balanced` | `task_head` | 620.0 | -0.2520 ± 0.2524 | 0.453 ± 0.145 | 0.4664 ± 0.235 | -0.4016 ± 0.313 | 2931.0 | 75.69 |

### Preregistered Gate Evaluation (`OBSERVED`)

- **`tabular_q` criterion (`>= 0.75` completion with `onehot_input` + replay):** **PASSED** (`1.000` completion, `+0.8403` return, `0.0000` forgetting vs `0.320` / `-0.4392` without context).
- **`snn_surrogate` criterion (`>= 0.70` completion AND `>= 0.40` forgetting reduction vs both own `no_memory` and `none_replay`):** **FAILED** in both modes:
  - `onehot_input`: completion `0.360`, forgetting `0.6752` (`+0.0288` reduction vs own `no_memory` `0.7040`; `+0.3740` vs `none_replay` `1.0492`).
  - `task_head`: completion `0.453`, forgetting `0.4664` (`-0.1236` **worse** vs own `no_memory` `0.3428`; `+0.5828` vs `none_replay` `1.0492`).
- **Seed-101 repeatability check:** **PASSED (bitwise identical)** across consecutive runs:
  - `snn_surrogate_onehot_replay_reservoir_balanced`: return `0.697333`, forgetting `-0.02`, bytes `134113`, replay steps `2090`, digest `edac3b7e28f48f3bad00d9d4c1d81d4e075819c4971e0d47276b96298e7d66bb` (`identical=true`).
  - `snn_surrogate_task_head_replay_reservoir_balanced`: return `-0.388`, forgetting `0.73`, bytes `134722`, replay steps `2983`, digest `5575ae8a006544d0ed47d009a35b983210879b8cbdb91888c5ace341ba612d36` (`identical=true`).

---

## 4. Honest Negative Results & Interpretation

1. **Goal aliasing was a sufficient explanation ONLY for `tabular_q`, NOT for `snn_surrogate` or `linear_rate` (`OBSERVED` / `DERIVED`):**
   - Giving `tabular_q` opaque `onehot_input` turned catastrophic replay collapse (`0.320` completion) into `1.000` completion and `0.0000` forgetting (`no_memory` and `replay` matched cleanly).
   - Once aliasing was removed, parametric `linear_rate` and `snn_surrogate` still struggled within 35-episode phases even **with isolated readouts (`task_head`, `no_memory`)**: `linear_rate_task_head_no_memory` attained only `0.573` completion (`+0.0525`) with `0.0000` forgetting, and `snn_surrogate_task_head_no_memory` attained `0.413` completion (`-0.2483`) with `0.3428` forgetting from shared hidden-trunk (`fc_in`) drift.
2. **Naive `reservoir+task_balanced` Q-replay degraded retention on context-separated parametric learners (`OBSERVED`):**
   - In `linear_rate_task_head`, adding replay during Phases 2–3 introduced `0.6284` forgetting (`0.0000 -> 0.6284`) and lowered return (`+0.0525 -> -0.2173`), even though task heads were strictly disjoint (`test_task_context.py`). Replaying un-filtered early exploratory/stale transitions from bounded buffer onto already-learned heads overwrote prior Q-estimates under `replay_steps=1` and `learning_rate=0.1` (`DERIVED`).
   - In `snn_surrogate`, replay lowered `onehot_input` return/completion (`-0.1771 / 0.480 -> -0.3936 / 0.360`) and slightly worsened `task_head` forgetting (`0.3428 -> 0.4664`), showing that gradient-based SNN trunk drift (`fc_in`), short 35-episode budgets, and un-curated replay targets remain unsolved bottlenecks beyond input aliasing.
3. **No post-hoc tuning performed:** Per card protocol, hyperparameters (`learning_rate=0.01`, `replay_steps=1`, `episodes_per_phase=35`) were frozen; `H3b` is recorded as falsified under these preregistered settings.

---

## 5. Limitations & Explicit Non-Claims

- Synthetic `5x5` Task-IL `GridWorld` only (`35` episodes/phase, `5` seeds); requires known discrete `task_id` at inference time.
- Wall clock exceeded `1200 s` slightly (`1281.221 s`) across 90 continual runs + matched from-scratch baselines + 4 repeatability runs on CPU.
- Does not establish Domain-IL, zero-shot transfer, AGI, biological plausibility, or general continually learning spiking policies.

---

## 6. Provenance & Reproduction

- Card: [experiments/cards/EXP-0008-phase2-task-context-replay.yaml](../cards/EXP-0008-phase2-task-context-replay.yaml)
- Local output artifact (gitignored): `artifacts/EXP-0008/comparison_summary.json` and `artifacts/EXP-0008/comparison_summary.csv`
- Reproduction command: `uv run python experiments/run_exp0008.py`
