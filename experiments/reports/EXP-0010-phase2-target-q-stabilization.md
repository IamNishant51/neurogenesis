# EXP-0010: Phase 2 Task-IL Delayed Target Q Stabilization

> **Preregistered Verdict (`OBSERVED`):** **Hypothesis `H3d` is REJECTED — Outcome C (`target-sync alone falsified`) under the preregistered `EXP-0010` criteria.** Adding delayed hard-synced target Q weights (`target_sync_steps = 100` TD updates across online + replay steps, `0` extra trainable parameters) cut mean forgetting on trunk-free `linear_rate_task_head` under `per_task_fifo` (`0.4640 -> 0.2284`, paired reduction `+0.2356 ± 0.3388`, `3/5` seeds `<= 0.014`) and improved `snn_surrogate_task_head` with `per_task_fifo` (`0.6932` in `EXP-0009` -> `0.3232`, return `+0.0083`, `0.573` completion), **but failed the `trunk_free_target_sync_gate` (`0.2284 > 0.15` and `0.520 < 0.55` under `per_task_fifo`; `0.5392` forgetting and `0.400` completion under `reservoir`)** and failed `snn_h3d_success_gate` (`< 0.70` completion and `< 0.25` forgetting reduction vs `live_td` / `no_memory`). Moving TD bootstrap targets alone does not eliminate parametric Q-head overwriting under `1:1` off-policy replay at `lr=0.1`.

---

## 1. Research Question, Task-IL Scope, and Hypothesis

- **Card:** [EXP-0010-phase2-target-q-stabilization.yaml](../cards/EXP-0010-phase2-target-q-stabilization.yaml) (`status: complete`, approved by `IamNishant51` on `2026-12-02`)
- **Paradigm Disclosure (Task-IL Only):** All conditioned learners (`onehot_input`, `task_head`) receive **only the opaque discrete `task_id` index** (`0, 1, 2`) at training and held-out `split="test"` probes (**Task-Incremental Learning / Task-IL**). Goal coordinates, obstacles, shortest paths, and held-out seeds are never exposed. These results are **not** un-cued **Domain-IL** or zero-shot unseen-task transfer.
- **Preregistered Question & Outcomes (`H3d` vs Outcomes B & C):** Under the `EXP-0008`/`EXP-0009` 3-task `5x5` sequential `GridWorld` protocol (`35` train episodes/phase, `capacity = 450`, `replay_policy = "task_balanced"`, `replay_steps = 1`, `seeds = [101..105]`), test whether replacing live TD(0) bootstrap targets (`target_sync_steps = 0`) with periodic hard-synced non-trainable target weights (`target_sync_steps = 100` TD updates across online + replay steps):
  - rescues trunk-free `linear_rate_task_head` replay (`forgetting <= 0.15`, `completion >= 0.55`), separating moving bootstrap targets (`Outcome C` if `linear_rate_task_head` remains `> 0.15` under both `reservoir` and `per_task_fifo`) from SNN `fc_in` shared-trunk drift (`Outcome B` if only `snn_surrogate` remains unresolved), and/or
  - lifts `snn_surrogate` to `>= 0.70` completion, `> 0.0` return, and `>= 0.25` forgetting drop vs both `live_td` replay and `snn_surrogate_task_head_no_memory_live_td` (`H3d` support).

---

## 2. Matched Budgets, Parameter Disclosure, and Compute Timing (`OBSERVED`)

- **Task Sequence:** `task_a_southeast` -> `task_b_northeast` -> `task_c_center_wall` (`35` train eps/phase, `5` `split="test"` eval eps/task, `discount=0.95`, `epsilon=0.1`, `lr`: `0.25` tabular / `0.1` linear / `0.01` SNN).
- **Zero Added Trainable Parameters:** Delayed target Q adds **0 trainable parameters** and **0 context bits**. Non-trainable frozen shadow weights match the live network size when `target_sync_steps = 100`: `random` (`0`), `tabular_q_onehot` (`236.0` active entries), `linear_rate_task_head` (`84` trainable + `84` frozen shadow), `snn_surrogate_task_head` (`620` trainable + `620` frozen shadow), `snn_surrogate_onehot` (`452` trainable + `452` frozen shadow).
- **No External Data / Zero Exclusions:** Zero Allen `VISp` data touched. Zero runs excluded; zero NaNs/Infs.
- **CPU Wall-Clock (`<= 1800 s` total, `<= 600 s`/group ceiling PASSED):** Executed sequentially across `--group` batches under `torch.set_num_threads(1)`:
  - `fast`: `9.664 s`
  - `snn_task_head_ctrl`: `105.266 s`
  - `snn_task_head_target`: `184.907 s`
  - `snn_onehot`: `224.772 s`
  - `repeatability`: `181.603 s`
  - **Total merged wall-clock:** **`706.212 s`** (vs `1800 s` ceiling).

---

## 3. Results Across 5 Seeds (`OBSERVED`; Mean ± Std on Held-Out `split="test"`)

| Condition | Context | Eviction | Sync | Params (+Shadow) | Syncs | Return ($\overline{R}_3$) | Completion ($\overline{C}_3$) | Forgetting ($\overline{F}$) | Mem Split (A/B/C) | Sec |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `random_no_memory` | `none` | `none` | 0 | 0 (+0) | 0.0 | -0.7285 ± 0.1546 | 0.200 ± 0.115 | 0.0000 ± 0.000 | — | 0.06 |
| `tabular_q_onehot_replay_reservoir_balanced` | `onehot_input` | `reservoir` | 0 | 236.0 (+0) | 0.0 | +0.8403 ± 0.0097 | 1.000 ± 0.000 | 0.0000 ± 0.000 | 141.6 / 142.4 / 166.0 | 0.28 |
| `linear_rate_task_head_no_memory_live_td` | `task_head` | `none` | 0 | 84 (+0) | 0.0 | +0.0525 ± 0.2661 | 0.573 ± 0.146 | 0.0000 ± 0.000 | — | 0.09 |
| `linear_rate_task_head_no_memory_target_sync` | `task_head` | `none` | 100 | 84 (+84) | 37.0 | +0.0395 ± 0.2586 | 0.573 ± 0.138 | 0.0000 ± 0.000 | — | 0.11 |
| `linear_rate_task_head_replay_reservoir_live_td` | `task_head` | `reservoir` | 0 | 84 (+0) | 0.0 | -0.2173 ± 0.3392 | 0.453 ± 0.185 | 0.6284 ± 0.481 | 97.2 / 71.6 / 281.2 | 0.28 |
| `linear_rate_task_head_replay_reservoir_target_sync` | `task_head` | `reservoir` | 100 | 84 (+84) | 69.4 | -0.3112 ± 0.4987 | 0.400 ± 0.291 | 0.5392 ± 0.684 | 121.6 / 95.8 / 232.6 | 0.29 |
| `linear_rate_task_head_replay_per_task_fifo_live_td` | `task_head` | `per_task_fifo` | 0 | 84 (+0) | 0.0 | -0.1352 ± 0.3436 | 0.493 ± 0.161 | 0.4640 ± 0.425 | 150.0 / 150.0 / 150.0 | 0.35 |
| `linear_rate_task_head_replay_per_task_fifo_target_sync` | `task_head` | `per_task_fifo` | 100 | 84 (+84) | 70.0 | -0.0936 ± 0.3366 | 0.520 ± 0.173 | 0.2284 ± 0.322 | 150.0 / 150.0 / 150.0 | 0.50 |
| `snn_surrogate_task_head_no_memory_live_td` | `task_head` | `none` | 0 | 620 (+0) | 0.0 | -0.2483 ± 0.4754 | 0.413 ± 0.260 | 0.3428 ± 0.465 | — | 19.57 |
| `snn_surrogate_task_head_replay_reservoir_live_td` | `task_head` | `reservoir` | 0 | 620 (+0) | 0.0 | -0.2520 ± 0.2524 | 0.453 ± 0.145 | 0.4664 ± 0.235 | 100.0 / 100.6 / 249.4 | 28.64 |
| `snn_surrogate_task_head_replay_reservoir_target_sync` | `task_head` | `reservoir` | 100 | 620 (+620) | 69.0 | -0.1440 ± 0.5871 | 0.480 ± 0.318 | 0.8268 ± 0.877 | 119.6 / 108.6 / 221.8 | 36.13 |
| `snn_surrogate_task_head_replay_per_task_fifo_target_sync` | `task_head` | `per_task_fifo` | 100 | 620 (+620) | 64.4 | +0.0083 ± 0.3260 | 0.573 ± 0.174 | 0.3232 ± 0.498 | 150.0 / 150.0 / 150.0 | 32.20 |
| `snn_surrogate_onehot_replay_reservoir_live_td` | `onehot_input` | `reservoir` | 0 | 452 (+0) | 0.0 | -0.3936 ± 0.6407 | 0.360 ± 0.335 | 0.6752 ± 0.730 | 125.4 / 117.8 / 206.8 | 31.78 |
| `snn_surrogate_onehot_replay_reservoir_target_sync` | `onehot_input` | `reservoir` | 100 | 452 (+452) | 65.2 | -0.2872 ± 0.4887 | 0.440 ± 0.293 | 0.6304 ± 0.561 | 115.6 / 127.8 / 206.6 | 32.55 |
| `snn_surrogate_onehot_replay_per_task_fifo_target_sync` | `onehot_input` | `per_task_fifo` | 100 | 452 (+452) | 70.0 | -0.5288 ± 0.2131 | 0.293 ± 0.130 | 0.8128 ± 0.456 | 150.0 / 150.0 / 150.0 | 39.77 |

### Preregistered Gate Evaluation, Paired Deltas, and Repeatability (`OBSERVED`)

- **`tabular_q_parity_gate` (`comp >= 0.75`):** **PASSED** (`1.000` completion, `+0.8403` return, `0.0000` forgetting).
- **`trunk_free_target_sync_gate` (`linear_rate_task_head` `forgetting <= 0.15` & `comp >= 0.55`):** **FAILED**.
  - `replay_reservoir_target_sync`: `mean_forgetting = 0.5392`, `completion = 0.400`, `return = -0.3112` (paired delta vs `live_td`: forgetting reduction `+0.0892 ± 1.0425`, return `-0.0939 ± 0.8112`, completion `-0.053 ± 0.468`).
  - `replay_per_task_fifo_target_sync`: `mean_forgetting = 0.2284`, `completion = 0.520`, `return = -0.0936` (paired delta vs `live_td`: forgetting reduction `+0.2356 ± 0.3388`, return `+0.0416 ± 0.1519`, completion `+0.027 ± 0.101`).
  - `no_memory_live_td`: retained `0.0000` forgetting (`0.573` completion, `+0.0525` return); `no_memory_target_sync` matched completion (`0.573`) and `0.0000` forgetting (`-0.0131 ± 0.4434` paired return difference).
- **`snn_h3d_success_gate`:** **FAILED** across all 4 target-stabilized SNN conditions:
  - `task_head + reservoir + target_sync`: `comp = 0.480`, `ret = -0.1440`, `forget = 0.8268` (`-0.3604` vs `reservoir_live_td`, `-0.4840` vs `no_memory_live_td`).
  - `task_head + per_task_fifo + target_sync`: `comp = 0.573`, `ret = +0.0083`, `forget = 0.3232` (`+0.1432` reduction vs `reservoir_live_td`, `+0.0196` vs `no_memory_live_td`).
  - `onehot + reservoir + target_sync`: `comp = 0.440`, `ret = -0.2872`, `forget = 0.6304` (`+0.0448` vs `reservoir_live_td`, `-0.2876` vs `task_head_no_memory_live_td`).
  - `onehot + per_task_fifo + target_sync`: `comp = 0.293`, `ret = -0.5288`, `forget = 0.8128` (`-0.1376` vs `reservoir_live_td`, `-0.4700` vs `task_head_no_memory_live_td`).
- **Overall Verdict (`Outcome_C_target_sync_falsified`):** Falsifies moving TD targets alone as sufficient to prevent replay head overwriting on trunk-free `linear_rate_task_head` under matched `1:1` replay at `lr=0.1`.
- **Seed-101 Repeatability (`PASSED`, bitwise identical):**
  - `snn_surrogate_task_head_replay_reservoir_target_sync`: `params=620 (+620)`, `syncs=71`, `return=0.680000`, `forgetting=-0.102`, `bytes=134407`, `replay_steps=3551`, `digest=b1575815de3031d9ba4c0459afe83adeb1ed80ac006b872d308ca3ca6137978c` (`identical=true`).
  - `snn_surrogate_onehot_replay_reservoir_target_sync`: `params=452 (+452)`, `syncs=83`, `return=-0.234667`, `forgetting=0.764`, `bytes=134290`, `replay_steps=4167`, `digest=fd9e1c067751bc4ab88b523463e4b536b6c8bf42cdaeebc66b830842e761f5eb` (`identical=true`).

---

## 4. Mechanistic Analysis of Negative Results (`OBSERVED` / `DERIVED`)

1. **Combining `per_task_fifo` + `target_sync_steps=100` helped markedly but left 2/5 linear seeds broken (`OBSERVED`):**
   - On `linear_rate_task_head_replay_per_task_fifo_target_sync`, seeds `101` (`0.000`), `102` (`0.014`), and `103` (`0.000`) retained Tasks A & B cleanly, reducing mean forgetting from `0.6284` (`reservoir live_td`) and `0.4640` (`per_task_fifo live_td`) down to `0.2284`.
   - However, **seed `104` (`0.426`, Task B `+0.848 -> +0.036`) and seed `105` (`0.702`, Task A `+0.104 -> -0.260`, Task B `+0.852 -> -0.188`)** still forgot heavily even with disjoint heads, balanced `150/150/150` newest transitions, and stationary 100-update targets.
   - Under `reservoir + target_sync`, seeds `104` (`-0.116`) and `105` (`-0.224`) recovered backwardly, yet seeds `101` (`0.930`), `102` (`0.754`), and `103` (`1.352`) collapsed (`0.5392` mean).
2. **Why disjoint linear heads still overwrite under `1:1` semi-gradient TD(0) (`DERIVED`):**
   - Even with fixed bootstrap targets for 100 updates, `replay_steps = 1` replays ~`2,300`–`3,500` transitions per run onto a 28-parameter `tanh(w · [1, obs])` linear head at `lr = 0.1` over a skewed or narrow off-policy state-action distribution (`per_task_fifo` holds `150` near-greedy transitions; `reservoir` holds stale exploratory transitions). High step-size off-policy semi-gradient updates on correlated state features still shift decision boundaries off solved trajectories (a well-known linear off-policy divergence / capacity-interference regime rather than purely moving bootstrap targets).
3. **`snn_surrogate` showed the same interaction plus shared-trunk drift (`OBSERVED` / `DERIVED`):**
   - Adding `target_sync_steps=100` to `snn_surrogate_task_head` with `per_task_fifo` produced the highest SNN completion/return of `EXP-0008`–`EXP-0010` (`0.573` completion, `+0.0083` return, `0.3232` forgetting, with `3/5` seeds at `-0.090` to `+0.074`), whereas `reservoir + target_sync` had higher mean forgetting (`0.8268`) due to severe collapse on seeds `102` (`1.466`), `103` (`0.942`), and `104` (`1.856`) despite `seed=101` reaching `0.933` completion (`+0.680` return). Because `linear_rate_task_head` already failed the trunk-free gate (`0.2284 > 0.15`), `EXP-0010` records `Outcome C` rather than `Outcome B`.
4. **Zero post-hoc tuning:** All hyperparameters (`target_sync_steps=100`, `lr`, `epsilon`, `discount`, `capacity=450`, `replay_steps=1`) remained frozen at preregistered values.

---

## 5. Limitations & Non-Claims

- Synthetic `5x5` Task-IL `GridWorld` only (`35` episodes/phase, `5` seeds, single `target_sync_steps = 100` cadence, `replay_steps = 1`).
- Results test fixed learning rates (`0.1` linear / `0.01` SNN), `1:1` online-to-replay update ratio, and unweighted semi-gradient TD(0) without replay-LR scaling, advantage/Huber loss, coverage-preserving curation, or shared-trunk regularization.
- Does not establish Domain-IL, zero-shot transfer, biological memory consolidation, or AGI.

---

## 6. Provenance & Reproduction

- Card: [EXP-0010-phase2-target-q-stabilization.yaml](../cards/EXP-0010-phase2-target-q-stabilization.yaml)
- Local artifacts (gitignored): `artifacts/EXP-0010/comparison_summary.json` and `artifacts/EXP-0010/comparison_summary.csv`
- Reproduction (split <= 600s/group):
  `uv run python experiments/run_exp0010.py --group fast && uv run python experiments/run_exp0010.py --group snn_task_head_ctrl && uv run python experiments/run_exp0010.py --group snn_task_head_target && uv run python experiments/run_exp0010.py --group snn_onehot && uv run python experiments/run_exp0010.py --group repeatability`
