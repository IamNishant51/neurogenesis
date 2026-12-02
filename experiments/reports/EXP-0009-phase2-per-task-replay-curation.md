# EXP-0009: Phase 2 Task-IL Per-Task FIFO Replay Curation

> **Preregistered Verdict (`OBSERVED`):** **Hypothesis `H3c` is REJECTED — Outcome C (`transition-age falsified`) under the preregistered `EXP-0009` criteria.** Dynamically curating episodic memory with `per_task_fifo` (`150.0 / 150.0 / 150.0` newest transitions per seen task, `0` extra parameters) preserved `tabular_q` parity (`0.987` completion, `0.0024` forgetting) and trimmed mean forgetting on trunk-free `linear_rate_task_head` relative to `reservoir` (`0.6284 -> 0.4640`, paired reduction `+0.1644`), **but failed the trunk-free gate (`0.4640 > 0.15`, `0.493 < 0.55` completion vs `0.0000` / `0.573` for `no_memory`)** and **worsened forgetting on `snn_surrogate`** (`task_head`: `0.4664 -> 0.6932`; `onehot_input`: `0.6752 -> 0.9952`). Even newest converged transitions corrupt disjoint linear heads under un-stabilized live semi-gradient TD(0) replay.

---

## 1. Research Question, Task-IL Scope, and Hypothesis

- **Card:** [EXP-0009-phase2-per-task-replay-curation.yaml](../cards/EXP-0009-phase2-per-task-replay-curation.yaml) (`status: complete`, approved by `IamNishant51` on `2026-12-02`)
- **Paradigm Disclosure (Task-IL Only):** All conditioned learners (`onehot_input`, `task_head`) receive **only the opaque discrete `task_id` index** (`0, 1, 2`) at training and held-out `split="test"` probes (**Task-Incremental Learning / Task-IL**). Goal coordinates, obstacles, shortest paths, and held-out seeds are never exposed. These results are **not** un-cued **Domain-IL** or zero-shot unseen-task transfer.
- **Preregistered Question & Outcomes (`H3c` vs Outcomes B & C):** Under the `EXP-0008` 3-task `5x5` sequential `GridWorld` protocol (`35` train episodes/phase, `capacity = 450`, `replay_policy = "task_balanced"`, `replay_steps = 1`, `seeds = [101..105]`), test whether replacing Vitter `reservoir` eviction with dynamic `per_task_fifo` (keeping the newest `capacity // len(seen_tasks)` transitions per seen task with zero future-task count knowledge):
  - rescues trunk-free `linear_rate_task_head` forgetting to `<= 0.15` (and completion `>= 0.55`), separating replay target staleness (`Outcome C` if falsified) from SNN `fc_in` shared-trunk drift (`Outcome B` if only `snn_surrogate` remains broken), and/or
  - lifts context-separated `snn_surrogate` to `>= 0.70` completion, `> 0.0` return, and `>= 0.25` forgetting drop (`H3c` support).

---

## 2. Matched Budgets, Parameter Disclosure, and Compute Timing (`OBSERVED`)

- **Task Sequence:** `task_a_southeast` -> `task_b_northeast` -> `task_c_center_wall` (`35` train eps/phase, `5` `split="test"` eval eps/task, `discount=0.95`, `epsilon=0.1`, `lr`: `0.25` tabular / `0.1` linear / `0.01` SNN).
- **Zero Added Parameters:** `per_task_fifo` adds **0** weights: `random` (`0`), `linear_rate_onehot` (`40`), `linear_rate_task_head` (`84`), `snn_surrogate_onehot` (`452`), `snn_surrogate_task_head` (`620`), `tabular_q_onehot` (`236.0` reservoir vs `240.0` per_task_fifo active entries).
- **No External Data / Zero Exclusions:** Zero Allen VISp data touched. Zero runs excluded; zero NaNs/Infs.
- **CPU Wall-Clock (`<= 1800 s` total, `<= 600 s`/group ceiling PASSED):** Executed sequentially across `--group` batches under `torch.set_num_threads(1)`:
  - `fast`: `24.972 s`
  - `snn_task_head`: `444.781 s`
  - `snn_onehot`: `378.876 s`
  - `repeatability`: `147.517 s`
  - **Total merged wall-clock:** **`996.146 s`** (vs `1800 s` ceiling).

---

## 3. Results Across 5 Seeds (`OBSERVED`; Mean ± Std on Held-Out `split="test"`)

| Condition | Context | Eviction | Params | Return ($\overline{R}_3$) | Completion ($\overline{C}_3$) | Forgetting ($\overline{F}$) | Mem Split (A/B/C) | Evicted | Sec |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `random_no_memory` | `none` | `none` | 0 | -0.7285 ± 0.1546 | 0.200 ± 0.115 | 0.0000 ± 0.000 | — | 0 | 0.16 |
| `tabular_q_onehot_replay_reservoir_balanced` | `onehot_input` | `reservoir` | 236.0 | +0.8403 ± 0.0097 | 1.000 ± 0.000 | 0.0000 ± 0.000 | 141.6 / 142.4 / 166.0 | 1337.8 | 0.38 |
| `tabular_q_onehot_replay_per_task_fifo_balanced` | `onehot_input` | `per_task_fifo` | 240.0 | +0.8107 ± 0.0636 | 0.987 ± 0.030 | 0.0024 ± 0.005 | 150.0 / 150.0 / 150.0 | 1315.4 | 0.31 |
| `linear_rate_task_head_no_memory` | `task_head` | `none` | 84.0 | +0.0525 ± 0.2661 | 0.573 ± 0.146 | 0.0000 ± 0.000 | — | 0 | 0.24 |
| `linear_rate_task_head_replay_reservoir_balanced` | `task_head` | `reservoir` | 84.0 | -0.2173 ± 0.3392 | 0.453 ± 0.185 | 0.6284 ± 0.481 | 97.2 / 71.6 / 281.2 | 2251.6 | 0.60 |
| `linear_rate_task_head_replay_per_task_fifo_balanced` | `task_head` | `per_task_fifo` | 84.0 | -0.1352 ± 0.3436 | 0.493 ± 0.161 | 0.4640 ± 0.425 | 150.0 / 150.0 / 150.0 | 2328.0 | 0.83 |
| `linear_rate_onehot_no_memory` | `onehot_input` | `none` | 40.0 | -0.3189 ± 0.2388 | 0.387 ± 0.159 | 0.7392 ± 1.009 | — | 0 | 0.26 |
| `linear_rate_onehot_replay_reservoir_balanced` | `onehot_input` | `reservoir` | 40.0 | -0.1779 ± 0.7234 | 0.453 ± 0.387 | 1.0840 ± 0.787 | 135.6 / 186.6 / 127.8 | 1315.2 | 0.41 |
| `linear_rate_onehot_replay_per_task_fifo_balanced` | `onehot_input` | `per_task_fifo` | 40.0 | -0.4496 ± 0.4908 | 0.320 ± 0.260 | 1.1316 ± 0.418 | 150.0 / 150.0 / 150.0 | 1221.2 | 0.57 |
| `snn_surrogate_task_head_no_memory` | `task_head` | `none` | 620.0 | -0.2483 ± 0.4754 | 0.413 ± 0.260 | 0.3428 ± 0.465 | — | 0 | 68.34 |
| `snn_surrogate_task_head_replay_reservoir_balanced` | `task_head` | `reservoir` | 620.0 | -0.2520 ± 0.2524 | 0.453 ± 0.145 | 0.4664 ± 0.235 | 100.0 / 100.6 / 249.4 | 2481.0 | 48.26 |
| `snn_surrogate_task_head_replay_per_task_fifo_balanced` | `task_head` | `per_task_fifo` | 620.0 | -0.1995 ± 0.4420 | 0.480 ± 0.260 | 0.6932 ± 0.673 | 150.0 / 150.0 / 150.0 | 2456.2 | 84.33 |
| `snn_surrogate_onehot_no_memory` | `onehot_input` | `none` | 452.0 | -0.1771 ± 0.2703 | 0.480 ± 0.173 | 0.7040 ± 0.424 | — | 0 | 55.10 |
| `snn_surrogate_onehot_replay_reservoir_balanced` | `onehot_input` | `reservoir` | 452.0 | -0.3936 ± 0.6407 | 0.360 ± 0.335 | 0.6752 ± 0.730 | 125.4 / 117.8 / 206.8 | 2515.2 | 103.62 |
| `snn_surrogate_onehot_replay_per_task_fifo_balanced` | `onehot_input` | `per_task_fifo` | 452.0 | -0.3344 ± 0.4703 | 0.400 ± 0.275 | 0.9952 ± 0.372 | 150.0 / 150.0 / 150.0 | 2568.6 | 30.17 |

### Preregistered Gate Evaluation & Repeatability (`OBSERVED`)

- **`tabular_q_parity_gate` (`comp >= 0.75` and `forgetting <= 0.05`):** **PASSED** (`0.987` completion, `+0.8107` return, `0.0024` forgetting; slight drop vs `reservoir`'s `1.000` / `0.0000` because newest-150 trajectories lose rare off-path corrective states).
- **`trunk_free_replay_gate` (`linear_rate_task_head` `forgetting <= 0.15` & `comp >= 0.55`):** **FAILED** (`mean_forgetting = 0.4640`, `average_final_completion = 0.493`, `return = -0.1352`). Paired within-seed delta vs `reservoir`: return `+0.0821 ± 0.3888`, completion `+0.040 ± 0.186`, forgetting reduction `+0.1644 ± 0.5643` (min `-0.770`, max `+0.608`). Paired delta vs `no_memory`: return `-0.1877 ± 0.5026`, forgetting change `-0.4640 ± 0.4255`.
- **`snn_h3c_success_gate`:** **FAILED** for both `onehot_input` (`comp = 0.400`, `ret = -0.3344`, `forget = 0.9952`; `-0.2912` worse vs own `no_memory`, `-0.3200` worse vs `reservoir`) and `task_head` (`comp = 0.480`, `ret = -0.1995`, `forget = 0.6932`; `-0.3504` worse vs own `no_memory`, `-0.2268` worse vs `reservoir`).
- **Overall Verdict (`Outcome_C_transition_age_falsified`):** Falsifies early transition age alone as the root cause of replay head corruption.
- **Seed-101 Repeatability (`PASSED`, bitwise identical):**
  - `snn_surrogate_onehot_replay_per_task_fifo_balanced`: return `0.450667`, forgetting `0.568`, bytes `134351`, replay steps `2500`, digest `5606f9ab3f8e37b7a8df036953cd01865951b5081b23e74657ae9a89879ab887` (`identical=true`).
  - `snn_surrogate_task_head_replay_per_task_fifo_balanced`: return `-0.245333`, forgetting `0.700`, bytes `134296`, replay steps `3098`, digest `e86109d7b4ce11b5fdd73b9ea24e471cb89b2a43cbf9a4975277993f5b3a0018` (`identical=true`).

---

## 4. Mechanistic Analysis of Negative Results (`OBSERVED` / `DERIVED`)

1. **`per_task_fifo` worked mechanically, yet 3/5 `linear_rate_task_head` seeds still forgot (`OBSERVED`):** Every `per_task_fifo` run balanced the final `450` buffer to exact **`150.0 / 150.0 / 150.0`** records per task (`reservoir` skewed to `97.2 / 71.6 / 281.2` on `linear_rate_task_head`). Seeds `101` (`0.000` forgetting) and `103` (`0.000`) retained Tasks A & B cleanly, **while seeds `102` (`0.770`), `104` (`0.832`), and `105` (`0.718`: Task A `+0.104 -> +0.520`, Task B `+0.852 -> -1.000`) collapsed**.
2. **Why newest-only replay still corrupts parametric Q-heads (`DERIVED`):** Keeping only the last `150` converged steps narrows buffer coverage to near-greedy optimal state-action pairs (`epsilon=0.1`) while losing earlier negative/off-path state-action contrast. Repeatedly stepping semi-gradient TD(0) (`Q_live(s')` without a delayed target Q-network or Huber/advantage stabilization) over a narrow converged buffer drives linear Q extrapolation drift on unvisited/off-path states — causing both `linear_rate_task_head` forgetting (`0.4640`) and even sharper `snn_surrogate` collapse (`0.6932` / `0.9952`) than uniform `reservoir`.
3. **Zero post-hoc tuning:** All hyperparameters remained frozen at preregistered values.

---

## 5. Limitations & Non-Claims

- Synthetic `5x5` Task-IL `GridWorld` only (`35` episodes/phase, `5` seeds, single `per_task_fifo` quota `150`/task).
- Results test un-stabilized single-step semi-gradient Q-replay (`replay_steps=1`) without delayed target networks, action-coverage preservation, or gradient clipping.
- Does not establish Domain-IL, zero-shot transfer, biological memory consolidation, or AGI.

---

## 6. Provenance & Reproduction

- Card: [EXP-0009-phase2-per-task-replay-curation.yaml](../cards/EXP-0009-phase2-per-task-replay-curation.yaml)
- Local artifacts (gitignored): `artifacts/EXP-0009/comparison_summary.json` and `artifacts/EXP-0009/comparison_summary.csv`
- Reproduction (split <= 600s/group):
  `uv run python experiments/run_exp0009.py --group fast && uv run python experiments/run_exp0009.py --group snn_task_head && uv run python experiments/run_exp0009.py --group snn_onehot && uv run python experiments/run_exp0009.py --group repeatability`
