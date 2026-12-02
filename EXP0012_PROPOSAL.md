# NeuroGenesis EXP-0012 Proposal (`PROPOSED — AWAITING OWNER APPROVAL`)

> **Status (`PROPOSED`):** **EXP-0011** is complete (`status: complete`) on `main` (`7277ab6`). This document and [experiments/cards/EXP-0012-phase2-snn-trunk-stabilization.yaml](experiments/cards/EXP-0012-phase2-snn-trunk-stabilization.yaml) (`status: proposed`, `owner_approval: "pending"`) are **planning-only**. No EXP-0012 code, config schema change, or experiment run may start before explicit owner approval. Does not modify M0–M7 scope or touch external Allen `VISp` data.

---

## 1. Diagnosis Carrying Forward from EXP-0011 (`OBSERVED` / `DERIVED`)

1. **`replay_interval = 10` cured trunk-free `linear_rate_task_head` replay, isolating SNN trunk drift (`EXP-0011` Outcome B):**
   - Reducing replay cadence from `1:1` (`replay_interval = 1`) to `1:10` (`replay_interval = 10`, `0` added params) eliminated head-overwriting forgetting on trunk-free `linear_rate_task_head` under `live_td` (`per_task_fifo`: `0.4640 -> 0.0044 ± 0.0134`, `0.600` completion, `+0.0989` return; `reservoir`: `0.6284 -> -0.0016`, `0.587` completion, `+0.0792` return), passing `trunk_free_replay_cadence_gate`.
   - Meanwhile, all 5 `interval = 10` conditions on shared-trunk `snn_surrogate` **failed the preregistered `snn_h3e_success_gate`** (`< 0.70` completion).
2. **Where the best EXP-0011 SNN arm fell short (`OBSERVED` / `DERIVED`):**
   - `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10` dropped mean forgetting to `-0.0356` (`+0.0251` return, vs `0.3428` / `-0.2483` for `no_memory` and `0.3232` / `+0.0083` for `fifo+target_sync_interval1`), **but reached only `0.587` completion (`< 0.70`)**: `4/5` seeds failed `task_c_center_wall` (`-1.000`), and earlier Task A/B retention slipped on seeds `101` (`0.498` forgetting, `0.0` Task B) and `102` (`0.0` Task A).
   - Because `replay_interval = 10` updates shared `fc_in` (`224` weights/bias in `task_head` mode) `10x` more often on active Phase-2 (`Task C`) steps than on replayed prior-task (`A/B`) transitions while `SNNQLearner` applies a single global Adam learning rate (`0.01`) to both `fc_in` and disjoint `task_heads`, shared input representation drift and readout co-adaptation interference remain the primary SNN bottleneck (`Outcome B`).

---

## 2. Recommended Primary Mechanism for EXP-0012

**Recommended Mechanism (One Mechanism Only):** **Slow-trunk Adam learning-rate multiplier (`LearnerConfig.trunk_lr_scale = 0.1` on `SpikingPolicyNetwork.fc_in`; `1.0` = backward-compatible default).**

- **How it works:** When `trunk_lr_scale < 1.0` on `snn_surrogate`, `SNNQLearner` builds `torch.optim.Adam` with two explicit parameter groups:
  - `fc_in` (`fc_in.weight`, `fc_in.bias`; `224` params in `task_head`, `320` in `onehot_input`) receives `lr = learning_rate * trunk_lr_scale` (`0.001` when `trunk_lr_scale = 0.1`);
  - Readout heads (`fc_out` + `extra_heads`; `396` params in `task_head`, `132` in `onehot_input`) keep unscaled `lr = learning_rate` (`0.01`).
  When `trunk_lr_scale == 1.0`, `SNNQLearner` constructs the exact legacy single-group `torch.optim.Adam(self.network.parameters(), lr=learning_rate)`.
- **Why `trunk_lr_scale = 0.1` is the smallest testable change after `EXP-0011` (over phase-wise trunk freezing or EWC):**
  1. **Zero phase-boundary coupling & smallest diff:** Touches only `LearnerConfig` (`schema.py`), `SNNQLearner` (`snn.py`), and `build_learner` (`baselines.py`), leaving `continual.py`, `runner.py`, `EpisodicMemory`, `ReplaySampler`, `LIFCell`, `GridWorld`, and `LinearRateLearner` untouched. Neither EWC nor phase-wise freezing can avoid adding phase-boundary callbacks (`consolidate_task` / `freeze_trunk`) to `continual.py`.
  2. **Avoids Task-C plasticity lockout:** Hard phase-0 freezing stops `fc_in` adaptation completely after `task_a_southeast`—risking severe under-plasticity on `task_c_center_wall` (`0/5` `no_memory` scratch completion on seeds `101..104`) and locking in poor Phase-0 random seeds (`seed=102` got `0.0` Task A in `no_memory`). A `0.1x` trunk LR aligns `fc_in` movement with the `1:10` `replay_interval=10` timescale while keeping `fc_in` trainable for `Task B`/`C`, and lets fast `task_heads` (`lr = 0.01`) adapt over spiking hidden rates.
  3. **Zero extra model parameters or shadow/Fisher tensors:** Unlike EWC (which needs `fc_in` anchor copies + diagonal Fisher buffers = `+448..+896` shadow floats plus Fisher estimation passes), `trunk_lr_scale` adds **0 trainable parameters**, **0 non-trainable shadow weights**, and **0 task-boundary passes**.
- **Parameter & Optimizer State Disclosure (`OBSERVED` / `DERIVED`):**
  - Added trainable parameters: **`0`** (`snn_surrogate_task_head = 620`, `snn_surrogate_onehot = 452`, `linear_rate_task_head = 84`, `tabular_q_onehot` logs active entries, `random = 0`).
  - Added non-trainable model/shadow parameters: **`0`** (`target_shadow_parameter_count = 0` under `live_td` `target_sync_steps = 0`; no Fisher/anchor arrays).
  - Optimizer state: PyTorch Adam already maintains two moment buffers per trainable parameter (`exp_avg`, `exp_avg_sq` = `2 * 620 = 1,240` floats in `task_head`). Splitting into two `param_groups` adds **0 tensor elements**, only a second `lr` scalar in the Adam group metadata dict.

---

## 3. Preregistered Card Summary (`status: proposed`, `owner_approval: "pending"`)

Full specification: [experiments/cards/EXP-0012-phase2-snn-trunk-stabilization.yaml](experiments/cards/EXP-0012-phase2-snn-trunk-stabilization.yaml).

- **Task-IL Scope Explicit:** All conditioned learners receive **only the opaque discrete `task_id` index** (`0, 1, 2`) at train and held-out `split="test"` switches (**Task-IL only** — never un-cued Domain-IL or zero-shot unseen-task transfer).
- **Conditions (`13` conditions × `5` seeds `[101..105]` = `65` continual runs + from-scratch baselines + `2` seed-101 repeatability pairs):**
  - **Reference & Trunk-Free Controls (`fast`):** `random_no_memory`, `tabular_q_onehot_replay_reservoir_balanced` (`interval=1`), plus unchanged `linear_rate_task_head` (`no_memory_live_td`, `per_task_fifo_live_td_interval1`, `per_task_fifo_live_td_interval10`).
  - **SNN `1.0x` Trunk Controls (`snn_task_head_ctrl`):** `no_memory_live_td_trunk1_0`, `per_task_fifo_live_td_interval1_trunk1_0`, `per_task_fifo_live_td_interval10_trunk1_0` (**EXP-0011 best SNN arm**).
  - **SNN `0.1x` Slow-Trunk Primary Isolation (`snn_task_head_trunk_slow`):** `no_memory_live_td_trunk0_1`, `per_task_fifo_live_td_interval1_trunk0_1`, `per_task_fifo_live_td_interval10_trunk0_1` (**Primary `H3f` arm**, holding `replay_interval=10`, `per_task_fifo`, `live_td` fixed).
  - **Auxiliary SNN Ablations (`snn_auxiliary_ablation`):** `task_head_reservoir_live_td_interval10_trunk0_1` (`reservoir` vs `per_task_fifo`), `onehot_per_task_fifo_live_td_interval10_trunk0_1` (`onehot_input` vs `task_head`).
- **Compute Budget & Split Batches (`<= 600 s`/group, `<= 1800 s` total):** Calibrated from `EXP-0011` (`495.2 s` total; `3`-condition SNN groups ran in `108.58 s`–`150.061 s`). Every SNN group in `EXP-0012` has `<= 3` conditions via `--group {fast, snn_task_head_ctrl, snn_task_head_trunk_slow, snn_auxiliary_ablation, repeatability, all}` (~`100–160 s`/group, ~`530–600 s` total).
- **Success & Default-Retention Criteria (`OBSERVED` gate):** `H3f` passes only if `snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk0_1` reaches **`average_final_completion >= 0.70`** AND **`mean_forgetting <= 0.15`** (with `average_final_return > 0.0`, beating both `trunk1_0` `EXP-0011` control and `no_memory`/`interval1` controls, plus bitwise `seed=101` repeatability). **`MemoryConfig.replay_interval = 1` and `LearnerConfig.trunk_lr_scale = 1.0` remain the defaults until this gate passes and is separately approved.**

---

## 4. Small Implementation Plan (`NOT IMPLEMENTED — AWAITING OWNER APPROVAL`)

| Step | Scope | Likely Files to Change | Required Tests & Gates |
|---|---|---|---|
| **P2-14** | Add `trunk_lr_scale: float = 1.0` to `LearnerConfig` (`0.0 < value <= 1.0`, reject `bool`/`NaN`/`Inf` and non-`snn_surrogate` `!= 1.0`), omit `"trunk_lr_scale"` in `ExperimentConfig.to_dict()` when `== 1.0` so all `EXP-0001`–`EXP-0011` `config_hash()` digests remain unchanged. Wire into `build_learner` (`baselines.py`) and `SNNQLearner` (`snn.py`: dual Adam `param_groups` when `!= 1.0`, legacy single-group when `== 1.0`, checkpoint `save`/`load` backward compatibility). | `neurogenesis/config/schema.py`, `neurogenesis/learners/baselines.py`, `neurogenesis/learners/snn.py` | Unit tests for validation (`<=0`, `>1`, `bool`, non-`snn_surrogate`), legacy `config_hash()` identity when `1.0`, exact Adam param-group LR & parameter partitioning (`fc_in` vs heads), no unscaled trunk step / zero gradient leakage into inactive `task_head` weights, and `save`/`load` round-trip including legacy v1 checkpoints without `trunk_lr_scale`. |
| **P2-15** | Add `experiments/run_exp0012.py` executing split batches (`--group {fast, snn_task_head_ctrl, snn_task_head_trunk_slow, snn_auxiliary_ablation, repeatability, all}`), logging `trunk_lr_scale`, `fc_in_lr`, `parameter_count`, and merging results under gitignored `artifacts/EXP-0012/`. | `experiments/run_exp0012.py` | Smoke test `tests/smoke/test_exp0012_card_and_repeatability.py`: card schema/status/`13`-condition group wiring check (`<= 3` SNN conditions/group), `split="train"`-only memory enforcement, and bitwise deterministic `seed=101` repeatability digest with `replay_interval = 10` and `trunk_lr_scale = 0.1`. |
| **P2-16** | Only after owner card approval: set card `status: approved`, run `EXP-0012` groups (`<= 600 s`/group, `<= 1800 s` total), set card `status: complete`, publish `experiments/reports/EXP-0012-*.md`, update `research/CLAIMS_LEDGER.yaml` with `OBSERVED` verdict (`H3f`, `Outcome B`, or `Outcome C`), refresh manifest/checksums. | `experiments/cards/EXP-0012-*.yaml`, `experiments/reports/EXP-0012-*.md`, `research/CLAIMS_LEDGER.yaml` | Full suite: `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy neurogenesis tests`, `uv run pytest`, `sha256sum -c SHA256SUMS.txt` on LF blobs, zero tracked artifacts/secrets. |

### Key Implementation Risks & Mitigations
1. **Risk: Breaking `EXP-0001`–`EXP-0011` config hashes or optimizer trajectories.** *Gate:* `ExperimentConfig.to_dict()` MUST pop `learner["trunk_lr_scale"]` when `== 1.0`, and `SNNQLearner` MUST keep single-group `Adam(self.network.parameters(), lr=learning_rate)` when `== 1.0`.
2. **Risk: Gradient or unscaled-LR leakage across `fc_in` / disjoint heads.** *Gate:* Dedicated unit test asserts `fc_in` group LR equals `learning_rate * trunk_lr_scale`, head group LR equals `learning_rate`, step sizes on `fc_in` track `trunk_lr_scale`, and inactive `task_head` weights have exact `0.0` gradients and `0.0` parameter change.
3. **Risk: Checkpoint breakage across versions.** *Gate:* `SNNQLearner.load()` defaults `payload.get("trunk_lr_scale", 1.0)` when loading older `EXP-0001`–`EXP-0011` files, and restores exact `trunk_lr_scale` + Adam `param_groups` LRs for `EXP-0012` checkpoints.
4. **Risk: Under-plastic `fc_in` (`Outcome C`) or unanchored Adam drift (`Outcome B`).** *Gate:* Both failure modes are explicitly preregistered via `no_memory_trunk0_1`, `from-scratch` baselines, and `Outcome B`/`C` rules; zero post-hoc tuning (`trunk_lr_scale`, `lr`, `replay_interval`) is allowed.
