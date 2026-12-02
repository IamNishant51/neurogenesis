# EXP-0012: Phase 2 Task-IL SNN Trunk Stabilization (`trunk_lr_scale`)

> **Preregistered Verdict (`OBSERVED`):** **`H3f` is REJECTED (`Outcome_C_trunk_under_plasticity` triggered on un-replayed acquisition, while replayed `interval10 + per_task_fifo + trunk_lr_scale = 0.1` stayed at `0.640 < 0.70` completion despite clearing `forgetting <= 0.15`).** Under `no_memory`, slowing shared `fc_in` Adam LR from step 0 (`trunk_lr_scale = 0.1`, `lr_fc_in = 0.001` vs `1.0` -> `0.01`) degraded Phase-1 Task A return (`R_{1,0}`) from `+0.4632` to `-0.1072` (`drop = +0.5704 > 0.25`) and from-scratch Task A/B mean return from `+0.6428` to `-0.0020`, tripping the preregistered `Outcome_C_trunk_under_plasticity` failure rule. With `per_task_fifo` + `replay_interval = 10` active, Phase-1 Task A did not collapse (`+0.7728 ± 0.0443` vs `+0.1040` at `trunk1_0`; `scratch_ab = +0.6768`), and primary `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk0_1` improved over `trunk1_0` on return (`+0.1005` vs `+0.0251`) and completion (`0.640` vs `0.587`) with `mean_forgetting = 0.1176 <= 0.15`, **but missed the preregistered `>= 0.70` completion gate** because `4/5` seeds failed `task_c_center_wall`. Both `MemoryConfig.replay_interval = 1` and `LearnerConfig.trunk_lr_scale = 1.0` remain codebase defaults.

---

## 1. Research Question, Task-IL Scope, and Mechanism

- **Card:** [EXP-0012-phase2-snn-trunk-stabilization.yaml](../cards/EXP-0012-phase2-snn-trunk-stabilization.yaml) (`status: complete`, `owner_approval: "approved by IamNishant51 on 2026-12-02"`)
- **Paradigm Disclosure (Task-IL Only):** All conditioned learners (`onehot_input`, `task_head`) receive **only the opaque discrete `task_id` index** (`0, 1, 2`) at training switches and held-out `split="test"` probes (**Task-Incremental Learning / Task-IL**). Goal coordinates, obstacles, shortest paths, and test seeds are never exposed. Results are **not** un-cued **Domain-IL** or zero-shot unseen-task transfer.
- **Mechanism Under Test (`LearnerConfig.trunk_lr_scale = 0.1`):** For `snn_surrogate`, when `trunk_lr_scale != 1.0`, `SNNQLearner` builds a two-group `torch.optim.Adam` optimizer applying `lr = learning_rate * trunk_lr_scale` (`0.001`) to shared `fc_in` (`224` params in `task_head`; `320` in `onehot_input`) while keeping readout heads (`fc_out` + `extra_heads`: `396` / `132` params) at unscaled `lr = learning_rate` (`0.01`). `trunk_lr_scale = 1.0` keeps the legacy single-group Adam constructor.

---

## 2. Matched Budgets, Parameter Disclosure, and Compute Timing (`OBSERVED`)

- **Task Sequence:** `task_a_southeast` -> `task_b_northeast` -> `task_c_center_wall` (`35` train eps/phase, `5` `split="test"` eval eps/task, `discount=0.95`, `epsilon=0.1`, `capacity=450`, `replay_policy="task_balanced"`, `replay_steps=1` when triggered, `target_sync_steps=0` (`live_td`), `seeds=[101..105]`, `65` continual runs + from-scratch baselines + `2` seed-101 repeatability pairs).
- **Zero Added Parameters:** `trunk_lr_scale` adds **0 trainable parameters**, **0 shadow/Fisher/anchor parameters** (`target_shadow_parameter_count = 0`), **0 context bits**, and **0 extra Adam moment tensor elements**. Verbatim parameter counts: `random = 0`, `tabular_q_onehot = 236.0` active entries, `linear_rate_task_head = 84`, `snn_surrogate_task_head = 620` (`224 fc_in + 396 heads`), `snn_surrogate_onehot = 452` (`320 fc_in + 132 head`).
- **No External Data / Zero Exclusions:** Zero Allen `VISp` data touched. Zero runs excluded; zero NaNs/Infs.
- **CPU Wall-Clock (`<= 1800 s` total, `<= 600 s`/group ceiling PASSED):** Executed sequentially via `experiments/run_exp0012.py --group ...` under `torch.set_num_threads(1)`:
  - `fast`: `7.489 s`
  - `snn_task_head_ctrl`: `143.679 s`
  - `snn_task_head_trunk_slow`: `155.647 s`
  - `snn_auxiliary_ablation`: `92.285 s`
  - `repeatability`: `111.513 s`
  - **Total merged wall-clock:** **`510.613 s`** (vs `1800 s` ceiling).

---

## 3. Results Across 5 Seeds (`OBSERVED`; Mean ± Std on Held-Out `split="test"`)

| Condition | Ctx | Eviction | Int | Scale (`fc_in` LR) | Params | Replay / Env | Return ($\overline{R}_3$) | Comp ($\overline{C}_3$) | Forgetting ($\overline{F}$) | $R_{1,0}$ | Scratch A/B | Mem (A/B/C) | Sec |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `random_no_memory` | `none` | `none` | 1 | `1.0` (—) | 0 | 0 / 4951 | -0.7285 ± 0.1546 | 0.200 ± 0.115 | 0.0000 ± 0.0000 | -0.7888 | -0.7404 | — | 0.06 |
| `tabular_q_onehot_replay_reservoir_balanced` | `onehot` | `reservoir` | 1 | `1.0` (—) | 236.0 | 1788 / 1788 | +0.8403 ± 0.0097 | 1.000 ± 0.000 | 0.0000 ± 0.0000 | +0.8432 | +0.8420 | 141.6/142.4/166.0 | 0.28 |
| `linear_rate_task_head_no_memory_live_td` | `task_head` | `none` | 1 | `1.0` (—) | 84 | 0 / 3088 | +0.0525 ± 0.2661 | 0.573 ± 0.146 | 0.0000 ± 0.0000 | +0.3080 | +0.5760 | — | 0.10 |
| `linear_rate_task_head_replay_per_task_fifo_live_td_interval1` | `task_head` | `per_task_fifo` | 1 | `1.0` (—) | 84 | 2778 / 2778 | -0.1352 ± 0.3436 | 0.493 ± 0.161 | 0.4640 ± 0.4255 | +0.6776 | +0.5816 | 150.0/150.0/150.0 | 0.38 |
| `linear_rate_task_head_replay_per_task_fifo_live_td_interval10` | `task_head` | `per_task_fifo` | 10 | `1.0` (—) | 84 | 314 / 3148 | +0.0989 ± 0.2696 | 0.600 ± 0.149 | 0.0044 ± 0.0134 | +0.4448 | +0.4660 | 150.0/150.0/150.0 | 0.27 |
| `snn_surrogate_task_head_no_memory_live_td_trunk1_0` | `task_head` | `none` | 1 | `1.0` (`0.01`) | 620 | 0 / 3354 | -0.2483 ± 0.4754 | 0.413 ± 0.260 | 0.3428 ± 0.4648 | +0.4632 | +0.6428 | — | 18.46 |
| `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval1_trunk1_0` | `task_head` | `per_task_fifo` | 1 | `1.0` (`0.01`) | 620 | 2906 / 2906 | -0.1995 ± 0.4420 | 0.480 ± 0.260 | 0.6932 ± 0.6729 | +0.7264 | +0.3888 | 150.0/150.0/150.0 | 25.94 |
| `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk1_0` | `task_head` | `per_task_fifo` | 10 | `1.0` (`0.01`) | 620 | 378 / 3790 | +0.0251 ± 0.5302 | 0.587 ± 0.296 | -0.0356 ± 0.4984 | +0.1040 | +0.6372 | 150.0/150.0/150.0 | 22.59 |
| `snn_surrogate_task_head_no_memory_live_td_trunk0_1` | `task_head` | `none` | 1 | `0.1` (`0.001`) | 620 | 0 / 3623 | -0.1064 ± 0.3839 | 0.507 ± 0.224 | 0.0468 ± 0.1536 | -0.1072 | -0.0020 | — | 21.00 |
| `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval1_trunk0_1` | `task_head` | `per_task_fifo` | 1 | `0.1` (`0.001`) | 620 | 3153 / 3153 | +0.0480 ± 0.4197 | 0.613 ± 0.264 | 0.3456 ± 0.3688 | +0.5512 | +0.3388 | 150.0/150.0/150.0 | 31.82 |
| **`snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk0_1`** | `task_head` | `per_task_fifo` | 10 | `0.1` (`0.001`) | 620 | 332 / 3330 | **+0.1005 ± 0.2587** | **0.640 ± 0.153** | **0.1176 ± 0.4653** | **+0.7728** | **+0.6768** | 150.0/150.0/150.0 | 20.23 |
| `snn_surrogate_task_head_replay_reservoir_live_td_interval10_trunk0_1` | `task_head` | `reservoir` | 10 | `0.1` (`0.001`) | 620 | 343 / 3431 | +0.3237 ± 0.3276 | 0.787 ± 0.173 | 0.1748 ± 0.0939 | +0.8080 | +0.5272 | 100.6/119.2/230.2 | 20.87 |
| `snn_surrogate_onehot_replay_per_task_fifo_live_td_interval10_trunk0_1` | `onehot` | `per_task_fifo` | 10 | `0.1` (`0.001`) | 452 | 333 / 3334 | +0.0781 ± 0.3444 | 0.640 ± 0.214 | 0.3544 ± 0.4264 | +0.7856 | +0.4828 | 150.0/150.0/150.0 | 19.76 |

### Preregistered Gate Evaluation, Paired Deltas, and Repeatability (`OBSERVED`)

- **`tabular_q_parity_gate` (`comp >= 0.75`, `forget <= 0.05`):** **PASSED** (`1.000` completion, `+0.8403` return, `0.0000` forgetting).
- **`trunk_free_control_gate` (`linear_rate_task_head` `interval10` `forget <= 0.15` & `comp >= 0.55`, `no_memory` `0.0000`):** **PASSED** (`no_memory_live_td`: `0.0000` forgetting, `0.573` comp, `+0.0525` ret; `per_task_fifo_interval10`: `0.0044 ± 0.0134` forgetting, `0.600` comp, `+0.0989` ret).
- **`snn_h3f_success_gate`:** **FAILED** on primary `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk0_1`:
  - Thresholds (`comp >= 0.70`, `forget <= 0.15`, `ret > 0.0`): passed `mean_forgetting` (`0.1176 <= 0.15`) and `average_final_return` (`+0.1005 > 0.0`), **failed `average_final_completion >= 0.70` (`0.640 < 0.70`)**.
  - Paired comparisons: beat `trunk1_0_interval10` on return (`+0.0755 ± 0.5856`) and completion (`+0.0533 ± 0.3509`), and beat `interval1_trunk0_1` on return (`+0.0525`), completion (`+0.0267`), and forgetting (`+0.2280`), **but did not reduce forgetting below `no_memory_trunk0_1` (`0.1176` vs `0.0468`) or `trunk1_0_interval10` (`-0.0356`)**.
- **Overall Preregistered Verdict (`Outcome_C_trunk_under_plasticity`):** Without replay (`no_memory_trunk0_1` vs `no_memory_trunk1_0`), step-0 slow trunk LR dropped Phase-1 Task A return (`R_{1,0}`) by `+0.5704` (`+0.4632 -> -0.1072 > 0.25`) and scratch A/B return by `+0.6448` (`+0.6428 -> -0.0020`). With replay active (`per_task_fifo + interval10`), Phase-1 Task A and scratch A/B did **not** drop (`R_{1,0}` rose `+0.1040 -> +0.7728 ± 0.0443`; scratch A/B `+0.6372 -> +0.6768`), yet continual completion still stopped at `0.640 < 0.70` because `4/5` seeds failed `task_c_center_wall` (`-1.000` on `101, 102, 104, 105`; `-0.152` on `103`) and seeds `101`/`105` lost `task_b` (`forgetting = 1.104 / 1.132`).
- **Paired Deltas (`a - b` for return/comp, `b - a` for forgetting reduction):**
  - `i10_fifo_trunk0_1 vs i10_fifo_trunk1_0`: return `+0.0755 ± 0.5856`, comp `+0.0533 ± 0.3509`, forget reduction `-0.1532 ± 0.2152`.
  - `i10_fifo vs i1_fifo` at `trunk0_1`: return `+0.0525 ± 0.4955`, comp `+0.0267 ± 0.3004`, forget reduction `+0.2280 ± 0.4616`.
  - `i10_fifo vs no_memory` at `trunk0_1`: return `+0.2069 ± 0.3496`, comp `+0.1333 ± 0.1944`, forget reduction `-0.0708 ± 0.5041`.
  - `i10_fifo vs i10_reservoir` at `trunk0_1`: return `-0.2232 ± 0.3355`, comp `-0.1467 ± 0.1966`, forget reduction `+0.0572 ± 0.4548`.
  - `task_head vs onehot` at `i10_fifo_trunk0_1`: return `+0.0224 ± 0.5116`, comp `0.0000 ± 0.3232`, forget reduction `+0.2368 ± 0.6282`.
- **Seed-101 Repeatability (`PASSED`, bitwise identical):**
  - `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk0_1`: `params=620`, `trunk_lr_scale=0.1`, `ret=-0.153333`, `comp=0.533333`, `forget=0.538`, `bytes=134323`, `replay_steps=327`, `env_steps=3274`, `digest=2208ce3fa7b314a4f76d6ec25e0b8d48bb582f7a5635cfe2fccd5f5bddbee245` (`identical=true`).
  - `snn_surrogate_onehot_replay_per_task_fifo_live_td_interval10_trunk0_1`: `params=452`, `trunk_lr_scale=0.1`, `ret=+0.06`, `comp=0.666667`, `forget=0.184`, `bytes=134208`, `replay_steps=320`, `env_steps=3202`, `digest=2dcffe790c798a642f9f1f62311532f39fef903fc510e5f0200d6139f5af97a6` (`identical=true`).

---

## 4. Mechanistic Diagnosis & Exploratory Secondary Finding (`OBSERVED` / `DERIVED`)

1. **Why `no_memory_trunk0_1` failed Task A without replay (`Outcome C`):** Without self-replay, 35 online episodes on `task_a_southeast` at `lr_fc_in = 0.001` did not reliably form spiking features (`seed 101: -0.036`, `seed 104: -0.740`, `seed 105: -1.000`). Adding `per_task_fifo` (`interval=10`) supplied offline self-replay during Phase 1 and pushed `R_{1,0}` to `5/5` Task A mastery (`+0.7728 ± 0.0443`), so slow `fc_in` LR only suffered under-plasticity in zero-replay isolation and on harder late `Task C`.
2. **Secondary Exploratory Observation — `reservoir` > `per_task_fifo` at `interval10 + trunk0_1` (`OBSERVED`, non-gate):** In the auxiliary ablation, `snn_surrogate_task_head_replay_reservoir_live_td_interval10_trunk0_1` reached **`0.787 ± 0.173` completion** and **`+0.3237 ± 0.3276` return** (`seed 103: 1.000`, `105: 0.933`, `104: 0.733`), beating `per_task_fifo` by `+0.1467` completion and `+0.2232` return, though `mean_forgetting = 0.1748` exceeded `0.15`. Under `task_balanced` sampling, `per_task_fifo` evicts early Task C exploration states and retains recent tail states, whereas `reservoir` retains a broader Task C trajectory sample (`230.2` Task C vs `150.0` in FIFO). Wait for a separate preregistered card before drawing any conclusion about `reservoir` vs `per_task_fifo` + post-Phase-0 EWC/consolidation.

---

## 5. Limitations & Non-Claims

- Synthetic `5x5` Task-IL `GridWorld` only (`35` episodes/phase, `5` seeds, `trunk_lr_scale` tested only at `{1.0, 0.1}`).
- `MemoryConfig.replay_interval = 1` and `LearnerConfig.trunk_lr_scale = 1.0` remain codebase defaults.
- Does not establish Domain-IL, zero-shot transfer, biological consolidation, or AGI.

---

## 6. Provenance & Reproduction

- Card: [EXP-0012-phase2-snn-trunk-stabilization.yaml](../cards/EXP-0012-phase2-snn-trunk-stabilization.yaml)
- Local artifacts (gitignored): `artifacts/EXP-0012/comparison_summary.json` and `artifacts/EXP-0012/comparison_summary.csv`
- Reproduction (split `<= 600 s`/group):
  `uv run python experiments/run_exp0012.py --group fast && uv run python experiments/run_exp0012.py --group snn_task_head_ctrl && uv run python experiments/run_exp0012.py --group snn_task_head_trunk_slow && uv run python experiments/run_exp0012.py --group snn_auxiliary_ablation && uv run python experiments/run_exp0012.py --group repeatability`
