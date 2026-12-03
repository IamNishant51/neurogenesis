# EXP-0013: Phase 2 Task-IL Post-Phase-0 Trunk Consolidation and Replay Coverage

> **Preregistered Verdict (`OBSERVED`):** **`H3g` is REJECTED (`Outcome_C_late_task_under_plasticity` triggered on both primary `post_phase0_trunk_lr_scale = 0.1` replay arms).** Keeping shared `fc_in` at full `learning_rate = 0.01` during Phase 0 before scaling to `0.001` at the Phase 0 -> Phase 1 boundary (`LearnerConfig.post_phase0_trunk_lr_scale = 0.1`) passed `snn_h3g_phase0_gate` cleanly: un-replayed `no_memory_postp0_trunk0_1` matched `no_memory_trunk1_0` Phase-1 Task A return (`R_{1,0} = +0.4632`, `abs_diff = 0.0000 <= 0.10`), beat `step0_trunk0_1` (`-0.1072`) by `+0.5704 > +0.25`, and improved `no_memory` final metrics (`+0.0504` return, `0.587` completion, `-0.0916` forgetting vs `-0.2483` / `0.413` / `0.3428`). However, under `replay_interval = 10`, **both** primary `postp0_trunk0_1` replay arms failed the `>= 0.70` completion gate and dropped below matched unconsolidated `trunk1_0`: `per_task_fifo + postp0_trunk0_1` fell to **`0.520` completion (`< 0.587`)** and `-0.0683` return (`0.0764` forgetting; Task C `R_{3,2}` dropped `+0.2944 > 0.25`, `-0.6592 -> -0.9536`), while `reservoir + postp0_trunk0_1` fell to **`0.453` completion (`< 0.573`)**, `-0.1997` return, and `0.4392` forgetting (Task B `R_{2,1}` dropped `+0.2600 > 0.25`, `+0.7448 -> +0.4848`; Task C `0/5`, `-1.000`). All three defaults (`MemoryConfig.replay_interval = 1`, `LearnerConfig.trunk_lr_scale = 1.0`, `LearnerConfig.post_phase0_trunk_lr_scale = 1.0`) remain unchanged.

---

## 1. Research Question, Task-IL Scope, and Mechanism

- **Card:** [EXP-0013-phase2-trunk-consolidation-and-coverage.yaml](../cards/EXP-0013-phase2-trunk-consolidation-and-coverage.yaml) (`status: complete`, `owner_approval: "approved by IamNishant51 on 2026-12-03"`)
- **Paradigm Disclosure (Task-IL Only):** All conditioned learners (`onehot_input`, `task_head`) receive **only the opaque discrete `task_id` index** (`0, 1, 2`) at training switches and held-out `split="test"` probes (**Task-Incremental Learning / Task-IL**). Goal coordinates, obstacles, shortest paths, and test seeds are never exposed. Results are **not** un-cued **Domain-IL** or zero-shot unseen-task transfer.
- **Mechanism Under Test (`LearnerConfig.post_phase0_trunk_lr_scale = 0.1`, default `1.0`):** For `snn_surrogate`, when `trunk_lr_scale != 1.0` or `post_phase0_trunk_lr_scale != 1.0`, `SNNQLearner` builds a two-group `torch.optim.Adam` optimizer (`fc_in` vs `fc_out + extra_heads`). During Phase 0 (`task_a_southeast`), `fc_in` uses `learning_rate * trunk_lr_scale` (`0.01` for `postp0_trunk0_1`). Immediately after Phase 0 completes in `continual.py` (`cross_phase0_boundary()`, firing once), `fc_in` LR scales to `learning_rate * post_phase0_trunk_lr_scale` (`0.001`), while readout heads remain at `learning_rate` (`0.01`) across all phases. `trunk_lr_scale = 1.0` and `post_phase0_trunk_lr_scale = 1.0` preserve the legacy single-group Adam constructor.

---

## 2. Matched Budgets, Parameter Disclosure, and Compute Timing (`OBSERVED`)

- **Task Sequence:** `task_a_southeast` -> `task_b_northeast` -> `task_c_center_wall` (`35` train eps/phase, `5` `split="test"` eval eps/task, `discount=0.95`, `epsilon=0.1`, `capacity=450`, `replay_policy="task_balanced"`, `replay_steps=1` when triggered, `target_sync_steps=0` (`live_td`), `seeds=[101..105]`, `70` continual runs + from-scratch baselines + `2` seed-101 repeatability pairs).
- **Zero Added Parameters:** `post_phase0_trunk_lr_scale` adds **0 trainable parameters**, **0 shadow/Fisher/anchor parameters** (`target_shadow_parameter_count = 0`), **0 context bits**, and **0 extra Adam moment tensor elements**. Verbatim parameter counts: `random = 0`, `tabular_q_onehot = 236.0` active entries, `linear_rate_task_head = 84`, `snn_surrogate_task_head = 620` (`224 fc_in + 396 heads`).
- **No External Data / Zero Exclusions:** Zero Allen `VISp` data touched. Zero runs excluded; zero NaNs/Infs.
- **CPU Wall-Clock (`<= 1800 s` aggregate, `<= 600 s`/group ceiling PASSED):** Executed sequentially via `experiments/run_exp0013.py --group ...` under `torch.set_num_threads(1)`:
  - `fast`: `12.832 s`
  - `snn_unconsolidated_ctrl`: `368.457 s`
  - `snn_step0_slow_ctrl`: `362.577 s`
  - `snn_post_phase0_consolidation`: `358.941 s`
  - `repeatability`: `305.819 s`
  - **Total merged wall-clock:** **`1408.626 s`** (vs `1800 s` ceiling).

---

## 3. Results Across 5 Seeds (`OBSERVED`; Mean ± Std on Held-Out `split="test"`)

| Condition | Ctx | Eviction | Int | Sched (`fc_in` LR) | Params | Replay / Env | Return ($\overline{R}_3$) | Comp ($\overline{C}_3$) | Forgetting ($\overline{F}$) | $R_{1,0}$ | $R_{2,1}$ | $R_{3,2}$ | Mem (A/B/C) | Sec |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `random_no_memory` | `none` | `none` | 1 | `1.0->1.0` (—) | 0 | 0 / 4951 | -0.7285 ± 0.1546 | 0.200 ± 0.115 | 0.0000 ± 0.0000 | -0.7888 | -0.6920 | -0.7048 | — | 0.13 |
| `tabular_q_onehot_replay_reservoir_balanced` | `onehot` | `reservoir` | 1 | `1.0->1.0` (—) | 236.0 | 1788 / 1788 | +0.8403 ± 0.0097 | 1.000 ± 0.000 | 0.0000 ± 0.0000 | +0.8432 | +0.8432 | +0.8344 | 141.6/142.4/166.0 | 0.49 |
| `linear_rate_task_head_no_memory_live_td` | `task_head` | `none` | 1 | `1.0->1.0` (—) | 84 | 0 / 3088 | +0.0525 ± 0.2661 | 0.573 ± 0.146 | 0.0000 ± 0.0000 | +0.3080 | +0.8496 | -1.0000 | — | 0.24 |
| `linear_rate_task_head_replay_per_task_fifo_live_td_interval10` | `task_head` | `per_task_fifo` | 10 | `1.0->1.0` (—) | 84 | 314 / 3148 | +0.0989 ± 0.2696 | 0.600 ± 0.149 | 0.0044 ± 0.0134 | +0.4448 | +0.8496 | -1.0000 | 150.0/150.0/150.0 | 0.57 |
| `linear_rate_task_head_replay_reservoir_live_td_interval10` | `task_head` | `reservoir` | 10 | `1.0->1.0` (—) | 84 | 312 / 3121 | +0.0792 ± 0.2636 | 0.587 ± 0.145 | -0.0016 ± 0.1146 | +0.4568 | +0.7776 | -1.0000 | 120.8/67.0/262.2 | 0.28 |
| `snn_surrogate_task_head_no_memory_live_td_trunk1_0` | `task_head` | `none` | 1 | `1.0->1.0` (`0.01->0.01`) | 620 | 0 / 3354 | -0.2483 ± 0.4754 | 0.413 ± 0.260 | 0.3428 ± 0.4648 | +0.4632 | +0.4776 | -1.0000 | — | 53.84 |
| `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk1_0` | `task_head` | `per_task_fifo` | 10 | `1.0->1.0` (`0.01->0.01`) | 620 | 378 / 3790 | +0.0251 ± 0.5302 | 0.587 ± 0.296 | -0.0356 ± 0.4984 | +0.1040 | +0.5584 | -0.6592 | 150.0/150.0/150.0 | 63.98 |
| `snn_surrogate_task_head_replay_reservoir_live_td_interval10_trunk1_0` | `task_head` | `reservoir` | 10 | `1.0->1.0` (`0.01->0.01`) | 620 | 357 / 3577 | +0.0221 ± 0.2222 | 0.573 ± 0.130 | 0.2492 ± 0.3097 | +0.6096 | +0.7448 | -1.0000 | 126.8/98.4/224.8 | 60.26 |
| `snn_surrogate_task_head_no_memory_live_td_step0_trunk0_1` | `task_head` | `none` | 1 | `0.1->0.1` (`0.001->0.001`) | 620 | 0 / 3623 | -0.1064 ± 0.3839 | 0.507 ± 0.224 | 0.0468 ± 0.1536 | -0.1072 | +0.6608 | -0.8408 | — | 58.30 |
| `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_step0_trunk0_1` | `task_head` | `per_task_fifo` | 10 | `0.1->0.1` (`0.001->0.001`) | 620 | 332 / 3330 | +0.1005 ± 0.2587 | 0.640 ± 0.153 | 0.1176 ± 0.4653 | +0.7728 | +0.5568 | -0.8304 | 150.0/150.0/150.0 | 57.48 |
| `snn_surrogate_task_head_replay_reservoir_live_td_interval10_step0_trunk0_1` | `task_head` | `reservoir` | 10 | `0.1->0.1` (`0.001->0.001`) | 620 | 343 / 3431 | +0.3237 ± 0.3276 | 0.787 ± 0.173 | 0.1748 ± 0.0939 | +0.8080 | +0.7776 | -0.2696 | 100.6/119.2/230.2 | 58.41 |
| `snn_surrogate_task_head_no_memory_live_td_postp0_trunk0_1` | `task_head` | `none` | 1 | `1.0->0.1` (`0.01->0.001`) | 620 | 0 / 3358 | +0.0504 ± 0.2416 | 0.587 ± 0.119 | -0.0916 ± 0.2178 | +0.4632 | +0.4560 | -0.9528 | — | 51.18 |
| **`snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_postp0_trunk0_1`** | `task_head` | `per_task_fifo` | 10 | `1.0->0.1` (`0.01->0.001`) | 620 | 377 / 3775 | **-0.0683 ± 0.2985** | **0.520 ± 0.152** | **0.0764 ± 0.2150** | +0.1040 | +0.7968 | -0.9536 | 150.0/150.0/150.0 | 65.34 |
| **`snn_surrogate_task_head_replay_reservoir_live_td_interval10_postp0_trunk0_1`** | `task_head` | `reservoir` | 10 | `1.0->0.1` (`0.01->0.001`) | 620 | 370 / 3705 | **-0.1997 ± 0.3632** | **0.453 ± 0.191** | **0.4392 ± 0.6448** | +0.6096 | +0.4848 | -1.0000 | 124.0/112.2/213.8 | 62.85 |

### Per-Seed Final Return and Completion (`OBSERVED`, Seeds `[101..105]`, Tasks `[A, B, C]`)

- `postp0_trunk0_1` (`no_memory`): `101: +0.228 (0.667)`, `102: -0.093 (0.533)`, `103: +0.219 (0.667)`, `104: -0.308 (0.400)`, `105: +0.207 (0.667)`.
- `postp0_trunk0_1` (`per_task_fifo + i10`): `101: +0.237 (0.667)`, `102: -0.388 (0.333)`, `103: -0.087 (0.533)`, `104: -0.335 (0.400)`, `105: +0.231 (0.667)`. (`0/5` Task C solved; seeds `102`/`104` stayed at `-1.000` on Task A from Phase 0.)
- `postp0_trunk0_1` (`reservoir + i10`): `101: -0.385 (0.333)`, `102: -0.183 (0.467)`, `103: +0.221 (0.667)`, `104: -0.703 (0.200)`, `105: +0.051 (0.600)`. (`0/5` Task C solved; seeds `101, 102, 104` lost Task B with forgetting `0.732, 0.404, 1.364`.)

### Preregistered Gate Evaluation, 3×3 Paired Contrasts, and Repeatability (`OBSERVED`)

- **`tabular_q_parity_gate` (`comp >= 0.75`, `forget <= 0.05`):** **PASSED** (`1.000` comp, `+0.8403` ret, `0.0000` forget).
- **`trunk_free_control_gate`:** **PASSED** (`linear_rate` `no_memory`: `0.0000` forget; `per_task_fifo + i10`: `0.0044` forget, `0.600` comp; `reservoir + i10`: `-0.0016` forget, `0.587` comp).
- **`snn_h3g_phase0_gate`:** **PASSED** (`no_memory_postp0_trunk0_1` `R_{1,0} = +0.4632` vs `trunk1_0 = +0.4632`, `abs_diff = 0.0000 <= 0.10`, gain over `step0_trunk0_1 = +0.5704 > +0.25`).
- **`snn_h3g_success_gate`:** **FAILED** on both primary `postp0_trunk0_1` arms -> **Verdict: `Outcome_C_late_task_under_plasticity`**:
  - `per_task_fifo + postp0_trunk0_1`: `comp = 0.520 < 0.70` (and `< 0.587` matched `trunk1_0`), `ret = -0.0683 <= 0.0`, `forget = 0.0764 <= 0.15`; Task C `R_{3,2}` dropped `+0.2944 > 0.25` vs `trunk1_0` (`-0.6592 -> -0.9536`).
  - `reservoir + postp0_trunk0_1`: `comp = 0.453 < 0.70` (and `< 0.573` matched `trunk1_0`), `ret = -0.1997 <= 0.0`, `forget = 0.4392 > 0.15`; Task B `R_{2,1}` dropped `+0.2600 > 0.25` vs `trunk1_0` (`+0.7448 -> +0.4848`).
- **3×3 Paired Contrasts (`a - b` for return/comp, `b - a` for forgetting reduction):**
  - `postp0 vs unconsolidated (no_memory)`: return `+0.2987 ± 0.6077`, comp `+0.1733 ± 0.3252`, forget reduction `+0.4344 ± 0.3817`.
  - `postp0 vs unconsolidated (per_task_fifo_i10)`: return `-0.0933 ± 0.5537`, comp `-0.0667 ± 0.2906`, forget reduction `-0.1120 ± 0.5329`.
  - `postp0 vs unconsolidated (reservoir_i10)`: return `-0.2219 ± 0.3729`, comp `-0.1200 ± 0.1966`, forget reduction `-0.1900 ± 0.6418`.
  - `postp0 vs step0 (no_memory)`: return `+0.1568 ± 0.3943`, comp `+0.0800 ± 0.2280`, forget reduction `+0.1384 ± 0.3213`.
  - `postp0 vs step0 (per_task_fifo_i10)`: return `-0.1688 ± 0.5096`, comp `-0.1200 ± 0.2642`, forget reduction `+0.0412 ± 0.5530`.
  - `postp0 vs step0 (reservoir_i10)`: return **`-0.5235 ± 0.2945`**, comp **`-0.3333 ± 0.1414`**, forget reduction `-0.2644 ± 0.6323`.
  - `reservoir vs per_task_fifo`: at `trunk1_0` (`-0.0029` ret, `-0.0133` comp, `-0.2848` forget red); at `step0_trunk0_1` (`+0.2232` ret, `+0.1467` comp, `-0.0572` forget red); at `postp0_trunk0_1` (`-0.1315` ret, `-0.0667` comp, `-0.3628` forget red).
- **Seed-101 Repeatability (`PASSED`, bitwise identical):**
  - `per_task_fifo + postp0_trunk0_1`: `params=620`, `ret=+0.237333`, `comp=0.666667`, `forget=0.0`, `bytes=134331`, `replay=328/3283`, `digest=10989f477c8ba88df90123dbdfbbf0af8fc9d94d94e673af55c448d233ec35a9` (`identical=true`).
  - `reservoir + postp0_trunk0_1`: `params=620`, `ret=-0.385333`, `comp=0.333333`, `forget=0.732`, `bytes=134576`, `replay=338/3380`, `digest=bc3070e1e7debdc80c0dcf08fef135309de90b37c720dbb8ef9da62e45c0b717` (`identical=true`).

---

## 4. Mechanistic Diagnosis (`OBSERVED` / `DERIVED`)

1. **Un-replayed Task A was fixed (`snn_h3g_phase0_gate` passed), yet replayed `postp0_trunk0_1` performed worse than both `trunk1_0` and `step0_trunk0_1` (`Outcome C`):**
   - Without replay (`no_memory`), post-Phase-0 consolidation worked as intended on Tasks A and B: `fc_in` learned Task A at `0.01`, then slowed to `0.001`, reducing `no_memory` forgetting from `0.3428` to `-0.0916` and raising completion from `0.413` to `0.587` (`4/5` seeds kept Tasks A+B), though `0/5` solved `task_c_center_wall` (`-0.9528`).
   - With `replay_interval = 10`, two bottlenecks combined against `postp0_trunk0_1`:
     (a) **Phase-0 fast-LR variance in `per_task_fifo`:** Under `lr_fc_in = 0.01`, `per_task_fifo` (`step0` `R_{1,0} = +0.7728` 5/5) was replaced by `1.0` Phase-0 `R_{1,0} = +0.1040` (`seeds 102, 104` both `-1.000` after Phase 0), and scaling `fc_in` down to `0.001` at Phase 1 prevented Task A recovery (`102, 104` stayed `-1.000`) while starving Task C (`-0.9536`, `0/5` solved).
     (b) **Phase-0 Adam trunk commitment vs `step0_trunk0_1 + reservoir`:** Under `reservoir`, `step0_trunk0_1` (`0.787` comp, `+0.3237` ret, `0.1748` forget) outperformed `postp0_trunk0_1` (`0.453` comp, `-0.1997` ret, `0.4392` forget) by `+0.3333` completion and `+0.5235` return (`5/5` seeds worse under `postp0`). Training `fc_in` at `0.01` during Phase 0 committed larger trunk weights/Adam second moments before dropping to `0.001`, leaving `fc_in` unable to adapt to `task_c_center_wall` (`0/5`, `-1.000`) and destabilizing Task B (`R_{2,1}` dropped `+0.2600`, forgetting `0.4392`).
2. **Next principled direction (`DERIVED`):** Global scalar `fc_in` LR reduction after Phase 0 cannot protect Task A/B features selectively while keeping full `0.01` plasticity on unused trunk units for structurally distinct `task_c_center_wall`—nor can it separate replay sampling from Phase-0/1 consolidation. Any follow-up card should test selective parameter-importance anchoring (e.g., diagonal Fisher/EWC on `fc_in`, keeping `0.01` plasticity on low-importance units) or representation-preserving replay rather than uniform post-Phase-0 LR decay.

---

## 5. Limitations & Non-Claims

- Synthetic `5x5` Task-IL `GridWorld` only (`35` episodes/phase, `5` seeds, `post_phase0_trunk_lr_scale` tested only at `{1.0, 0.1}`).
- `MemoryConfig.replay_interval = 1`, `LearnerConfig.trunk_lr_scale = 1.0`, and `LearnerConfig.post_phase0_trunk_lr_scale = 1.0` remain codebase defaults.
- Does not establish Domain-IL, zero-shot transfer, biological consolidation, or AGI.

---

## 6. Provenance & Reproduction

- Card: [EXP-0013-phase2-trunk-consolidation-and-coverage.yaml](../cards/EXP-0013-phase2-trunk-consolidation-and-coverage.yaml)
- Local artifacts (gitignored): `artifacts/EXP-0013/comparison_summary.json` and `artifacts/EXP-0013/comparison_summary.csv`
- Reproduction (split `<= 600 s`/group):
  `uv run python experiments/run_exp0013.py --group fast && uv run python experiments/run_exp0013.py --group snn_unconsolidated_ctrl && uv run python experiments/run_exp0013.py --group snn_step0_slow_ctrl && uv run python experiments/run_exp0013.py --group snn_post_phase0_consolidation && uv run python experiments/run_exp0013.py --group repeatability`
