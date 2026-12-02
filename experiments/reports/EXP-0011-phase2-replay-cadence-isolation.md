# EXP-0011: Phase 2 Task-IL Replay Cadence Isolation

> **Preregistered Verdict (`OBSERVED`):** **Preregistered `Outcome B` (`Trunk-Drift Isolated`) — `H3e` is REJECTED for `snn_surrogate`, while `trunk_free_replay_cadence_gate` PASSED cleanly on `linear_rate_task_head`.** Reducing replay frequency from `1:1` (`replay_interval = 1`) to `1:10` (`MemoryConfig.replay_interval = 10`, triggering `replay_steps = 1` once every 10 cumulative online steps, `0` extra parameters) eliminated head-overwriting forgetting on trunk-free `linear_rate_task_head` under `live_td` (`reservoir`: `0.6284 -> -0.0016` forgetting, `0.587` completion, `+0.0792` return; `per_task_fifo`: `0.4640 -> 0.0044 ± 0.0134` forgetting, `0.600` completion, `+0.0989` return) and cleared `<= 0.15` under `per_task_fifo + target_sync_steps=100` (`0.1196` forgetting, `0.587` completion, `+0.0752` return). On `snn_surrogate`, `task_head + per_task_fifo + live_td_interval10` dropped mean forgetting to `-0.0356` (`+0.0251` return, reducing forgetting by `0.3588` vs `fifo_target_interval1` and `0.3784` vs `no_memory_live_td`), **but stayed at `0.587 < 0.70` completion** while the remaining `interval10` SNN conditions retained `0.3228–0.7596` forgetting (`0.320–0.507` completion), isolating shared `fc_in` trunk drift / plasticity loss as the remaining SNN bottleneck.

---

## 1. Research Question, Task-IL Scope, and Hypothesis

- **Card:** [EXP-0011-phase2-replay-cadence-isolation.yaml](../cards/EXP-0011-phase2-replay-cadence-isolation.yaml) (`status: complete`, `owner_approval: "approved by IamNishant51 on 2026-12-02"`)
- **Paradigm Disclosure (Task-IL Only):** All conditioned learners (`onehot_input`, `task_head`) receive **only the opaque discrete `task_id` index** (`0, 1, 2`) at training and held-out `split="test"` probes (**Task-Incremental Learning / Task-IL**). Goal coordinates, obstacles, shortest paths, and held-out seeds are never exposed. These results are **not** un-cued **Domain-IL** or zero-shot unseen-task transfer.
- **Mechanism Under Test (`MemoryConfig.replay_interval = 10`):** Gate replay execution on `(step_offset + env_steps + 1) % replay_interval == 0` with `replay_steps = 1` and frozen learning rates (`0.25` tabular, `0.1` linear, `0.01` SNN). `replay_interval = 1` preserves bitwise legacy `1:1` behavior (`EXP-0001`–`EXP-0010`).

---

## 2. Matched Budgets, Parameter Disclosure, and Compute Timing (`OBSERVED`)

- **Task Sequence:** `task_a_southeast` -> `task_b_northeast` -> `task_c_center_wall` (`35` train eps/phase, `5` `split="test"` eval eps/task, `discount=0.95`, `epsilon=0.1`, `capacity=450`, `replay_policy="task_balanced"`, `seeds=[101..105]`, `90` continual runs + from-scratch baselines + `2` seed-101 repeatability pairs).
- **Zero Added Parameters:** `replay_interval = 10` adds **0 trainable parameters**, **0 shadow parameters**, and **0 context bits**. Counts logged verbatim: `random` (`0`), `tabular_q_onehot` (`236.0` active entries), `linear_rate_task_head` (`84` trainable + `0` or `84` frozen target shadow), `snn_surrogate_task_head` (`620` trainable + `0` or `620` frozen target shadow), `snn_surrogate_onehot` (`452` trainable + `0` or `452` frozen target shadow).
- **No External Data / Zero Exclusions:** Zero Allen `VISp` data touched. Zero runs excluded; zero NaNs/Infs.
- **CPU Wall-Clock (`<= 1800 s` total, `<= 600 s`/group ceiling PASSED):** Executed sequentially via `experiments/run_exp0011.py --group ...` under `torch.set_num_threads(1)`:
  - `fast`: `11.65 s`
  - `snn_task_head_ctrl`: `108.58 s`
  - `snn_task_head_interval10`: `150.061 s`
  - `snn_onehot_interval10`: `98.2 s`
  - `repeatability`: `126.709 s`
  - **Total merged wall-clock:** **`495.2 s`** (vs `1800 s` ceiling).

---

## 3. Results Across 5 Seeds (`OBSERVED`; Mean ± Std on Held-Out `split="test"`)

| Condition | Ctx | Eviction | Int | Sync | Params (+Shad) | Replay / Env | Return ($\overline{R}_3$) | Comp ($\overline{C}_3$) | Forgetting ($\overline{F}$) | Mem (A/B/C) | Sec |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `random_no_memory` | `none` | `none` | 1 | 0 | 0 (+0) | 0 / 4951 | -0.7285 ± 0.1546 | 0.200 ± 0.115 | 0.0000 ± 0.0000 | — | 0.06 |
| `tabular_q_onehot_replay_reservoir_balanced` | `onehot` | `reservoir` | 1 | 0 | 236.0 (+0) | 1788 / 1788 | +0.8403 ± 0.0097 | 1.000 ± 0.000 | 0.0000 ± 0.0000 | 141.6/142.4/166.0 | 0.28 |
| `linear_rate_task_head_no_memory_live_td` | `task_head` | `none` | 1 | 0 | 84 (+0) | 0 / 3088 | +0.0525 ± 0.2661 | 0.573 ± 0.146 | 0.0000 ± 0.0000 | — | 0.10 |
| `linear_rate_task_head_replay_reservoir_live_td_interval1` | `task_head` | `reservoir` | 1 | 0 | 84 (+0) | 2702 / 2702 | -0.2173 ± 0.3392 | 0.453 ± 0.185 | 0.6284 ± 0.4808 | 97.2/71.6/281.2 | 0.24 |
| `linear_rate_task_head_replay_reservoir_target_sync_interval1` | `task_head` | `reservoir` | 1 | 100 | 84 (+84) | 3494 / 3494 | -0.3112 ± 0.4987 | 0.400 ± 0.291 | 0.5392 ± 0.6840 | 121.6/95.8/232.6 | 0.35 |
| `linear_rate_task_head_replay_reservoir_live_td_interval10` | `task_head` | `reservoir` | 10 | 0 | 84 (+0) | 312 / 3121 | +0.0792 ± 0.2636 | 0.587 ± 0.145 | -0.0016 ± 0.1146 | 120.8/67.0/262.2 | 0.13 |
| `linear_rate_task_head_replay_reservoir_target_sync_interval10` | `task_head` | `reservoir` | 10 | 100 | 84 (+84) | 361 / 3609 | -0.2800 ± 0.5177 | 0.413 ± 0.276 | 0.5112 ± 0.6089 | 122.8/92.0/235.2 | 0.15 |
| `linear_rate_task_head_replay_per_task_fifo_live_td_interval1` | `task_head` | `per_task_fifo` | 1 | 0 | 84 (+0) | 2778 / 2778 | -0.1352 ± 0.3436 | 0.493 ± 0.161 | 0.4640 ± 0.4255 | 150.0/150.0/150.0 | 0.36 |
| `linear_rate_task_head_replay_per_task_fifo_target_sync_interval1` | `task_head` | `per_task_fifo` | 1 | 100 | 84 (+84) | 3533 / 3533 | -0.0936 ± 0.3366 | 0.520 ± 0.173 | 0.2284 ± 0.3216 | 150.0/150.0/150.0 | 0.51 |
| `linear_rate_task_head_replay_per_task_fifo_live_td_interval10` | `task_head` | `per_task_fifo` | 10 | 0 | 84 (+0) | 314 / 3148 | +0.0989 ± 0.2696 | 0.600 ± 0.149 | 0.0044 ± 0.0134 | 150.0/150.0/150.0 | 0.28 |
| `linear_rate_task_head_replay_per_task_fifo_target_sync_interval10` | `task_head` | `per_task_fifo` | 10 | 100 | 84 (+84) | 357 / 3574 | +0.0752 ± 0.2645 | 0.587 ± 0.145 | 0.1196 ± 0.2402 | 150.0/150.0/150.0 | 0.34 |
| `snn_surrogate_task_head_no_memory_live_td` | `task_head` | `none` | 1 | 0 | 620 (+0) | 0 / 3354 | -0.2483 ± 0.4754 | 0.413 ± 0.260 | 0.3428 ± 0.4648 | — | 19.61 |
| `snn_surrogate_task_head_replay_per_task_fifo_target_sync_interval1` | `task_head` | `per_task_fifo` | 1 | 100 | 620 (+620) | 3258 / 3258 | +0.0083 ± 0.3260 | 0.573 ± 0.174 | 0.3232 ± 0.4982 | 150.0/150.0/150.0 | 29.96 |
| `snn_surrogate_task_head_replay_reservoir_target_sync_interval10` | `task_head` | `reservoir` | 10 | 100 | 620 (+620) | 343 / 3437 | -0.3000 ± 0.4071 | 0.440 ± 0.239 | 0.5868 ± 0.7527 | 115.6/103.0/231.4 | 22.63 |
| `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10` | `task_head` | `per_task_fifo` | 10 | 0 | 620 (+0) | 378 / 3790 | +0.0251 ± 0.5302 | 0.587 ± 0.296 | -0.0356 ± 0.4984 | 150.0/150.0/150.0 | 23.06 |
| `snn_surrogate_task_head_replay_per_task_fifo_target_sync_interval10` | `task_head` | `per_task_fifo` | 10 | 100 | 620 (+620) | 352 / 3531 | -0.1675 ± 0.3769 | 0.507 ± 0.219 | 0.3228 ± 0.8916 | 150.0/150.0/150.0 | 22.00 |
| `snn_surrogate_onehot_replay_reservoir_target_sync_interval10` | `onehot` | `reservoir` | 10 | 100 | 452 (+452) | 342 / 3420 | -0.4741 ± 0.3831 | 0.320 ± 0.228 | 0.7596 ± 0.6049 | 119.2/123.6/207.2 | 22.21 |
| `snn_surrogate_onehot_replay_per_task_fifo_target_sync_interval10` | `onehot` | `per_task_fifo` | 10 | 100 | 452 (+452) | 358 / 3580 | -0.3259 ± 0.2115 | 0.400 ± 0.115 | 0.4212 ± 0.5574 | 150.0/150.0/150.0 | 21.92 |

### Preregistered Gate Evaluation, Paired Deltas, and Repeatability (`OBSERVED`)

- **`tabular_q_parity_gate` (`comp >= 0.75`, `forget <= 0.05`):** **PASSED** (`1.000` completion, `+0.8403` return, `0.0000` forgetting).
- **`trunk_free_replay_cadence_gate` (`linear_rate_task_head` `forgetting <= 0.15` & `comp >= 0.55`, `no_memory_live_td` `0.0000` forgetting):** **PASSED** across **3 of 4** `replay_interval = 10` arms:
  - `reservoir_live_td_interval10`: **PASS** (`-0.0016 ± 0.1146` forgetting, `0.587` completion, `+0.0792` return; paired forgetting drop vs `interval1`: `+0.6300 ± 0.4402`).
  - `reservoir_target_sync_interval10`: **FAIL** (`0.5112 ± 0.6089` forgetting, `0.413` completion, `-0.2800` return; paired forgetting drop vs `interval1`: `+0.0280 ± 0.4826`).
  - `per_task_fifo_live_td_interval10`: **PASS** (`0.0044 ± 0.0134` forgetting, `0.600` completion, `+0.0989` return; paired forgetting drop vs `interval1`: `+0.4596 ± 0.4207`).
  - `per_task_fifo_target_sync_interval10`: **PASS** (`0.1196 ± 0.2402` forgetting, `0.587` completion, `+0.0752` return; paired forgetting drop vs `interval1`: `+0.1088 ± 0.1924`).
  - `no_memory_live_td`: retained exact `0.0000` forgetting (`0.573` completion, `+0.0525` return).
- **`snn_h3e_success_gate` (`comp >= 0.70`, `ret > 0.0`, forgetting reduction `>= 0.15` vs both `fifo_target_interval1` and `no_memory_live_td`):** **FAILED** across all 5 `interval10` SNN conditions:
  - `task_head + per_task_fifo + live_td + interval10`: passed return (`+0.0251 > 0.0`) and both forgetting-reduction margins (`+0.3588` vs `fifo_target_interval1` `0.3232`; `+0.3784` vs `no_memory` `0.3428`, achieving `-0.0356` mean forgetting), **but failed the completion threshold (`0.587 < 0.70`)**.
  - All other 4 SNN `interval10` conditions failed completion (`0.320–0.507`), return (`-0.4741` to `-0.1675`), and forgetting (`0.3228–0.7596`).
- **Overall Verdict (`Outcome_B_trunk_drift_isolated`):** `trunk_free_replay_cadence_gate` passed cleanly while all `snn_surrogate_task_head` `interval10` conditions remained `< 0.70` completion (`0.440–0.587`) or `>= 0.25` forgetting (`0.3228–0.5868`), cleanly isolating shared `fc_in` trunk drift.
- **Seed-101 Repeatability (`PASSED`, bitwise identical):**
  - `snn_surrogate_task_head_replay_per_task_fifo_target_sync_interval10`: `params=620 (+620)`, `syncs=46`, `return=-0.782667`, `forgetting=1.528`, `bytes=134353`, `replay_steps=421`, `env_steps=4214`, `digest=5ee2ae3b79f0064e3c0c1e30b49dbbb3681fd2b3a49008c7b86ab4db840a4f7e` (`identical=true`).
  - `snn_surrogate_onehot_replay_per_task_fifo_target_sync_interval10`: `params=452 (+452)`, `syncs=42`, `return=-0.386667`, `forgetting=0.0`, `bytes=134164`, `replay_steps=384`, `env_steps=3844`, `digest=2d35e9a7f1c699dea8c0baac5a3575bb4566948dfede1a00b5815f919c8d3afa` (`identical=true`).

---

## 4. Mechanistic Diagnosis (`OBSERVED` / `DERIVED`)

1. **`1:1` replay volume (`~2,700–3,500` updates) caused `EXP-0008`–`EXP-0010` linear-head forgetting (`OBSERVED`):**
   - Cutting replay cadence `10x` (`~312–314` updates) dropped trunk-free `linear_rate_task_head` `live_td` forgetting from `0.6284` to `-0.0016` (`reservoir`) and from `0.4640` to `0.0044` (`per_task_fifo`, worst seed `0.0280`), even **slightly surpassing `no_memory_live_td`** on return (`+0.0989` vs `+0.0525`) and completion (`0.600` vs `0.573`).
   - Why `linear_rate_task_head` plateaus near `0.587–0.600` completion: every seed (`101`–`105`) solved `task_a`/`task_b` reliably (except `seed=105` on `task_a`) while `task_c_center_wall` stayed `-1.000` under linear state features `tanh(w · [1, obs])` (`OBSERVED`).
2. **Adding `target_sync_steps=100` on top of `interval10` degraded stability relative to `live_td + interval10` (`OBSERVED`):**
   - On `linear_rate_task_head`, `target_sync_steps=100 + interval10` raised forgetting (`reservoir`: `-0.0016 -> 0.5112`; `per_task_fifo`: `0.0044 -> 0.1196`).
   - On `snn_surrogate_task_head`, `per_task_fifo + live_td_interval10` achieved `-0.0356` forgetting (`+0.0251` return, `0.587` comp, including `1.000` on `seed=105`), whereas `per_task_fifo + target_sync_interval10` suffered `0.3228` forgetting (`-0.1675` return, `0.507` comp). Under sparser `1:10` replay (`~350` replay updates across `~3,530` online steps), freezing bootstrap targets for `100` total TD updates keeps stale Q-targets on infrequent replayed tasks across `~38` sync boundaries (`DERIVED`).
3. **Why SNN still stopped below `0.70` completion (`Outcome B`, `DERIVED`):**
   - With shared `fc_in` weights (`6 -> 32` or `9 -> 32`) updated `10x` more often by online `Task C` steps than by replayed prior tasks (`A/B`) and without trunk regularization or EWC/SI/slow-trunk plasticity, `task_head` SNN lost `Task A/B` precision on some seeds (`101`, `102`) and failed to learn non-linear `task_c_center_wall` on `4/5` seeds (`101–104`) under the 35-episode Adam budget.

---

## 5. Limitations & Non-Claims

- Synthetic `5x5` Task-IL `GridWorld` only (`35` episodes/phase, `5` seeds, `replay_interval` tested only at `{1, 10}`).
- `replay_interval = 1` remains the backward-compatible default in `MemoryConfig` until a trunk-stabilized SNN experiment passes `>= 0.70` completion.
- Does not establish Domain-IL, zero-shot transfer, biological consolidation, or AGI.

---

## 6. Provenance & Reproduction

- Card: [EXP-0011-phase2-replay-cadence-isolation.yaml](../cards/EXP-0011-phase2-replay-cadence-isolation.yaml)
- Local artifacts (gitignored): `artifacts/EXP-0011/comparison_summary.json` and `artifacts/EXP-0011/comparison_summary.csv`
- Reproduction (split <= 600s/group):
  `uv run python experiments/run_exp0011.py --group fast && uv run python experiments/run_exp0011.py --group snn_task_head_ctrl && uv run python experiments/run_exp0011.py --group snn_task_head_interval10 && uv run python experiments/run_exp0011.py --group snn_onehot_interval10 && uv run python experiments/run_exp0011.py --group repeatability`
