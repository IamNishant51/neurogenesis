# NeuroGenesis EXP-0010 Proposal (`PROPOSED — AWAITING OWNER APPROVAL`)

> **Status (`PROPOSED`):** **EXP-0009** is complete (`status: complete`) and merged into `main` (`4354fcb`). Per `AGENTS.md` and `experiments/EXPERIMENT_PROTOCOL.md`, **EXP-0010** implementation is gated on owner approval of [experiments/cards/EXP-0010-phase2-target-q-stabilization.yaml](experiments/cards/EXP-0010-phase2-target-q-stabilization.yaml) (`status: proposed`, `owner_approval: "pending"`). Does not touch M0–M7 scope or external Allen `VISp` data.

---

## 1. Diagnosis Carrying Forward from EXP-0009 (`OBSERVED` / `DERIVED`)

1. **`per_task_fifo` preserved tabular parity, but transition age alone was falsified (`EXP-0009` Outcome C):**
   - On `tabular_q_onehot`, balanced recency (`150.0 / 150.0 / 150.0`) held **`0.987` completion, `+0.8107` return, `0.0024` forgetting**.
   - On trunk-free `linear_rate_task_head` (`0` shared trunk parameters across tasks), `per_task_fifo` trimmed mean forgetting relative to `reservoir` (`0.6284 -> 0.4640`), **but still failed the `<= 0.15` gate** (`0.493` completion, `-0.1352` return vs `0.0000` forgetting / `0.573` completion / `+0.0525` return for `no_memory`; `3/5` seeds collapsed `0.718–0.832`).
   - On shared-trunk `snn_surrogate`, `per_task_fifo` **worsened forgetting** relative to both `no_memory` and `reservoir` (`task_head`: `0.3428 / 0.4664 -> 0.6932`; `onehot_input`: `0.7040 / 0.6752 -> 0.9952`).
2. **Primary suspect isolated cleanly (`DERIVED`):**
   - Even with disjoint heads and strictly newest converged transitions, every online and replay update currently evaluates $\max_{a'} Q_{\text{live}}(s', a')$ directly on live weights (`baselines.py:264`, `snn.py:363,420`). Repeating semi-gradient TD(0) against a shifting live bootstrap target (`replay_steps=1`) causes positive feedback / Q extrapolation drift on visited and off-path states, compounded under `per_task_fifo` by narrower `150`-step state-action contrast.

---

## 2. Recommended Primary Mechanism for EXP-0010

**Recommended Mechanism (One Mechanism Only):** **Delayed hard-synced target Q-weights (`LearnerConfig.target_sync_steps = 100` TD updates, `0` = legacy live TD).**

- **How it works:** Maintain a frozen, non-trainable snapshot of the learner's parameters (`_target_head_weights` in `LinearRateLearner`; `_target_network` with `requires_grad_(False)` in `SNNQLearner`). Both online `observe()` and replay `observe_replay()` evaluate $\max_{a'} Q_{\text{target}}(s', a')$ from that frozen snapshot (`persist_state=False` on SNN, passing existing `_post_act_state` online or `_zero_lif_state()` during replay), perform the TD update strictly on live weights, increment `_td_update_count`, and copy live weights into target every `target_sync_steps` TD updates (`_td_update_count % target_sync_steps == 0`). Setting `target_sync_steps = 0` disables the snapshot and preserves legacy `EXP-0001`–`EXP-0009` execution identically.
- **Why delayed hard sync is the smallest testable change (vs Polyak averaging or simultaneous trunk changes):**
  1. **Single integer knob, zero extra trainable DOF:** Hard periodic sync avoids tuning a floating-point soft decay constant (`tau`), keeps targets strictly stationary across 100-update windows (whereas Polyak targets still drift on every replay step), and adds **0 gradient-updated parameters**.
  2. **Clean trunk-free causality test first:** Testing `target_sync_steps = 100` alongside `live_td` (`0`) and `no_memory` controls on trunk-free `linear_rate_task_head` under both `reservoir` (broader state coverage) and `per_task_fifo` (balanced recency) isolates whether moving TD targets caused `EXP-0008`/`EXP-0009` replay forgetting — completely free of `fc_in` trunk interference.
  3. **Diagnostic clarity for `snn_surrogate` (`Outcome B`):** Only if target stabilization cures disjoint `linear_rate_task_head` replay yet leaves `snn_surrogate_task_head` forgetting high / completion `< 0.70` does Phase 2 earn a trunk-stabilization intervention (`fc_in` regularization/slow LR) in a follow-up card. No `LIFCell`, SNN topology, STDP, R-STDP, `MetaController`, or `M7` changes are mixed in here.

---

## 3. Preregistered Card Summary (`status: proposed`, `owner_approval: "pending"`)

Full specification: [experiments/cards/EXP-0010-phase2-target-q-stabilization.yaml](experiments/cards/EXP-0010-phase2-target-q-stabilization.yaml).

- **Task-IL Scope Explicit:** Conditioned conditions expose only discrete `task_id` index (`0, 1, 2`) at train and held-out `split="test"` phase switches (**Task-IL only** — never un-cued Domain-IL or zero-shot unseen-task transfer).
- **Conditions (`15` conditions × `5` seeds `[101..105]` = `75` continual runs + from-scratch baselines + `2` seed-101 repeatability pairs):**
  - **Reference / Parity (`fast`):** `random_no_memory`, `tabular_q_onehot_replay_reservoir_balanced`.
  - **Primary Trunk-Free Isolation (`fast`, `linear_rate_task_head`):** `no_memory_live_td`, `no_memory_target_sync`, `replay_reservoir_live_td`, `replay_reservoir_target_sync`, `replay_per_task_fifo_live_td`, `replay_per_task_fifo_target_sync`.
  - **Secondary SNN Tier (`snn_surrogate`):**
    - `snn_task_head_ctrl`: `no_memory_live_td`, `replay_reservoir_live_td`.
    - `snn_task_head_target`: `replay_reservoir_target_sync`, `replay_per_task_fifo_target_sync`.
    - `snn_onehot`: `replay_reservoir_live_td`, `replay_reservoir_target_sync`, `replay_per_task_fifo_target_sync`.
- **Compute Budget & Split Batches (`<= 600 s`/group, `<= 1800 s` total):** Calibrated from `EXP-0009` (`996.146 s` over 6 SNN conditions + 2 repeatability pairs). Grouping keeps every SNN batch `<= 3` conditions (`<= ~450 s`, hard `600 s` cap) via `--group {fast, snn_task_head_ctrl, snn_task_head_target, snn_onehot, repeatability, all}`.
- **Parameter & Leakage Rules:** Trainable parameters stay fixed (`linear_rate_task_head=84`, `snn_surrogate_task_head=620`, `snn_surrogate_onehot=452`), with frozen shadow copy sizes logged separately (`target_shadow_parameter_count`). Strict `split="train"` enforcement; target sync depends solely on online `_td_update_count % 100 == 0` with zero held-out/future leakage and zero Allen `VISp` data.

---

## 4. Small Implementation Plan (`NOT IMPLEMENTED — AWAITING OWNER APPROVAL`)

| Step | Scope | Likely Files to Change | Required Tests & Gates |
|---|---|---|---|
| **P2-08** | Add `target_sync_steps: int = 0` to `LearnerConfig` with strict validation (`>= 0`, reject `bool` and non-TD kinds `random`/`tabular_q`/`snn_fixed`/`snn_stdp`/`snn_rstdp` when `> 0`) and strip `"target_sync_steps"` in `ExperimentConfig.to_dict()` when `0` so legacy `config_hash()` stays bitwise unchanged. Implement `_target_head_weights` / `_target_network` (`requires_grad_(False)`), `_td_update_count`, periodic hard sync, and backward-compatible checkpoint save/load (`SNNQLearner.save/load` with `.get("target_sync_steps", 0)` fallback; exclude frozen target copy from trainable `parameter_count`). | `neurogenesis/config/schema.py`, `neurogenesis/learners/baselines.py`, `neurogenesis/learners/snn.py` | Unit tests in `tests/unit/test_target_network.py`: config validation + legacy `config_hash()` equality when `0`, target weights stay frozen for updates `1..N-1` and match live weights on update `N`, online + replay TD targets read frozen snapshot, no gradient/optimizer flow into `_target_network`, `SNNQLearner.save/load` preserves `_target_network` + `_td_update_count` and still loads old `EXP-0001..0009` checkpoints. |
| **P2-09** | Add `experiments/run_exp0010.py` implementing the split batches (`--group {fast, snn_task_head_ctrl, snn_task_head_target, snn_onehot, repeatability, all}`) and incremental JSON/CSV merge under gitignored `artifacts/EXP-0010/`, logging trainable + shadow parameter counts and `target_sync_count`. | `experiments/run_exp0010.py` | Smoke test `tests/smoke/test_exp0010_card_and_repeatability.py`: card schema/status/fields validation, group wiring check, and deterministic `seed=101` repeatability digest with `target_sync_steps=100` (`linear_rate_task_head` + `snn_surrogate`). |
| **P2-10** | Only after owner card approval: update card `status: approved`, run EXP-0010 groups (`<= 600s` each, `<= 1800s` total), mark card `status: complete`, write `experiments/reports/EXP-0010-phase2-target-q-stabilization.md` reporting observed outcomes (H3d / Outcome B / Outcome C), update `research/CLAIMS_LEDGER.yaml`, refresh manifests/checksums. | `experiments/cards/EXP-0010-*.yaml`, `experiments/reports/EXP-0010-*.md`, `research/CLAIMS_LEDGER.yaml` | Full suite: `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy neurogenesis tests`, `uv run pytest`, `EXP-0001..EXP-0009` compatibility/repeatability checks intact, checksum audit, zero tracked artifacts/secrets. |

### Key Implementation Risks & Backward-Compatibility Gates (`EXP-0001`–`EXP-0009`)
1. **Risk: Breaking `EXP-0001`–`EXP-0009` config hashes (`schema.py`).** *Mitigation:* `ExperimentConfig.to_dict()` MUST omit `target_sync_steps` when `== 0`, mirroring how `context.mode == "none"` is popped (`schema.py:424-425`), preserving exact config hashes across all M0–EXP-0009 tests.
2. **Risk: SNN target forward perturbing live LIF hidden state or receiving gradients (`snn.py`).** *Mitigation:* Freeze `_target_network` with `requires_grad_(False)`, keep `_optimizer` bound solely to `self.network.parameters()`, and call `self._target_network(..., persist_state=False)` inside `with torch.no_grad():`.
3. **Risk: Target checkpoint drift or breaking legacy M1–EXP-0009 `.pt` loads / M7 `evolution.py` (`evolution.py` stays frozen at `target_sync_steps=0`).** *Mitigation:* Keep `schema_version: 1` optional keys (`.get("target_sync_steps", 0)`) in `SNNQLearner.save/load`, leave `M7` `save_policy_checkpoint` untouched, and reject `target_sync_steps > 0` outside `linear_rate`/`snn_surrogate`.
4. **Risk: Slowing 35-episode online convergence or exceeding wall clock.** *Mitigation:* `linear_rate_task_head_no_memory_target_sync` directly measures online convergence impact without replay, `<= 3` SNN conditions per `--group` hold each run `<= 600s`, and zero post-hoc hyperparameter tuning is permitted after seeing results.
