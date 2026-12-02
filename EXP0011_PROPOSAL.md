# NeuroGenesis EXP-0011 Proposal (`PROPOSED — AWAITING OWNER APPROVAL`)

> **Status (`PROPOSED`):** **EXP-0010** is complete (`status: complete`) on `main` (`95802db`). **EXP-0011** is **not implemented and not run**; this proposal awaits owner (`IamNishant51`) approval of [experiments/cards/EXP-0011-phase2-replay-cadence-isolation.yaml](experiments/cards/EXP-0011-phase2-replay-cadence-isolation.yaml) (`status: proposed`, `owner_approval: "pending"`). Does not modify M0–M7 scope or touch external Allen `VISp` data.

---

## 1. Diagnosis Carrying Forward from EXP-0010 (`OBSERVED` / `DERIVED`)

1. **Delayed target Q alone was falsified (`EXP-0010` Outcome C):**
   - On trunk-free `linear_rate_task_head` (`0` shared trunk parameters across tasks), combining `per_task_fifo` (`150.0 / 150.0 / 150.0`) with `target_sync_steps = 100` cut mean forgetting from `0.4640` to **`0.2284`** (`0.520` completion, `-0.0936` return), **but failed the preregistered `<= 0.15` forgetting / `>= 0.55` completion gate** (`2/5` seeds still collapsed: `seed=104` at `0.426` and `seed=105` at `0.702`), while `reservoir + target_sync` remained at `0.5392` forgetting (`0.400` completion).
   - On `snn_surrogate_task_head`, `per_task_fifo + target_sync_steps = 100` reached `0.573` completion, `+0.0083` return, and `0.3232` forgetting (`EXP-0008`–`EXP-0010` best SNN result), still short of the `>= 0.70` completion gate.
2. **Remaining suspects (`DERIVED`):**
   - Under `replay_steps = 1` on every online step (`1:1` replay update ratio), each continual run executes `~2,300–3,500` off-policy semi-gradient TD(0) replay updates onto a 28-parameter `tanh(w · [1, obs])` linear head at `lr = 0.1` (and into Adam moments on shared `fc_in` in `snn_surrogate`).
   - Remaining causes to separate cleanly: **(a) 1:1 replay update ratio**, **(b) replay learning-rate pressure**, **(c) narrow state-action coverage**, and **(d) SNN `fc_in` trunk drift**.

---

## 2. Recommended Primary Mechanism for EXP-0011

**Recommended Mechanism (One Mechanism Only):** **Sub-1:1 replay cadence (`MemoryConfig.replay_interval = 10`, triggering 1 replay transition every 10 cumulative online training steps; `1` = legacy 1:1 cadence).**

- **How it works:** Keep `replay_steps = 1` and all learning rates (`0.25` tabular, `0.1` linear, `0.01` SNN) frozen, and gate replay sampling in `continual.py` (`_train_phase`) and `runner.py` so replay executes only when `(step_offset + env_steps + 1) % replay_interval == 0` (every step when `replay_interval == 1`).
- **Why `replay_interval = 10` is the smallest testable change before replay-LR scaling, coverage curation, or SNN trunk regularization:**
  1. **Minimal diff, zero learner/checkpoint changes:** Touches only `MemoryConfig` (`schema.py`) and the replay trigger guard (`continual.py`, `runner.py`). Adds **0 trainable parameters**, **0 shadow parameters**, **0 context bits**, and preserves `SNNQLearner` / `LinearRateLearner` / `EpisodicMemory` internals untouched.
  2. **Cleanly avoids Adam moment distortion on SNN:** Unlike per-step replay-LR scaling (which still feeds `1:1` off-policy replay gradients into `SNNQLearner`'s shared Adam `exp_avg` / `exp_avg_sq` buffers every online step, or cancels out under loss scaling), `replay_interval = 10` reduces replay gradient updates uniformly by `10x` across `linear_rate` and `snn_surrogate` while **reducing** SNN CPU wall-clock time.
  3. **Trunk-free causal isolation first:** Testing `replay_interval = 10` vs `1` across both `live_td` (`0`) and `target_sync_steps = 100` under `reservoir` and `per_task_fifo` on trunk-free `linear_rate_task_head` cleanly isolates whether `1:1` replay update volume caused `EXP-0010` Outcome C before adding replay-LR scaling, coverage curation, or `fc_in` trunk regularization.

---

## 3. Preregistered Card Summary (`status: proposed`, `owner_approval: "pending"`)

Full specification: [experiments/cards/EXP-0011-phase2-replay-cadence-isolation.yaml](experiments/cards/EXP-0011-phase2-replay-cadence-isolation.yaml).

- **Task-IL Scope Explicit:** All conditioned learners receive **only the opaque discrete `task_id` index** (`0, 1, 2`) at train and held-out `split="test"` switches (**Task-IL only** — never un-cued Domain-IL or zero-shot unseen-task transfer).
- **Conditions (`18` conditions × `5` seeds `[101..105]` = `90` continual runs + from-scratch baselines + `2` seed-101 repeatability pairs):**
  - **Reference / Parity (`fast`):** `random_no_memory`, `tabular_q_onehot_replay_reservoir_balanced` (`replay_interval=1`).
  - **Primary Trunk-Free Isolation (`fast`, `linear_rate_task_head`):** `no_memory_live_td`, plus `2 × 2 × 2` matrix over `{reservoir, per_task_fifo} × {live_td, target_sync=100} × {interval1, interval10}`.
  - **Secondary SNN Tier (`snn_surrogate`):**
    - `snn_task_head_ctrl`: `no_memory_live_td`, `replay_per_task_fifo_target_sync_interval1`.
    - `snn_task_head_interval10`: `replay_reservoir_target_sync_interval10`, `replay_per_task_fifo_live_td_interval10`, `replay_per_task_fifo_target_sync_interval10`.
    - `snn_onehot_interval10`: `replay_reservoir_target_sync_interval10`, `replay_per_task_fifo_target_sync_interval10`.
- **Compute Budget & Split Batches (`<= 600 s`/group, `<= 1800 s` total):** Calibrated from `EXP-0010` (`706.212 s` across `7` SNN conditions + `2` repeatability pairs). Every SNN group has `<= 3` conditions via `--group {fast, snn_task_head_ctrl, snn_task_head_interval10, snn_onehot_interval10, repeatability, all}`.
- **Parameter & Leakage Controls:** `0` added trainable/shadow/context parameters (`linear_rate_task_head=84`, `snn_surrogate_task_head=620`, `snn_surrogate_onehot=452`, plus frozen `target_sync` shadow logged separately). Strict `split="train"` enforcement; zero future-task leakage; zero Allen `VISp` data.

---

## 4. Small Implementation Plan (`NOT IMPLEMENTED — AWAITING OWNER APPROVAL`)

| Step | Scope | Likely Files to Change | Required Tests & Gates |
|---|---|---|---|
| **P2-11** | Add `replay_interval: int = 1` to `MemoryConfig` (`>= 1`, reject `bool`) and pop `"replay_interval"` in `ExperimentConfig.to_dict()` when `== 1` so all `EXP-0001`–`EXP-0010` `config_hash()` digests remain bitwise identical. Gate replay loops in `continual.py` (`_train_phase`) and `runner.py` (`run_experiment`) on `(step_offset + env_steps + 1) % replay_interval == 0`. | `neurogenesis/config/schema.py`, `neurogenesis/experiments/continual.py`, `neurogenesis/experiments/runner.py` | Unit & integration tests in `tests/unit/test_replay_sampler.py` (or `tests/unit/test_config_and_manifest.py` + `tests/integration/test_continual_learning.py`): `replay_interval` validation (`>= 1`, rejects `0`, `< 0`, `bool`), legacy `config_hash()` equality when `== 1`, exact replay count scaling (`~1/10` replay steps when `replay_interval=10`), and zero `split != "train"` leakage. |
| **P2-12** | Add `experiments/run_exp0011.py` implementing split batches (`--group {fast, snn_task_head_ctrl, snn_task_head_interval10, snn_onehot_interval10, repeatability, all}`) and incremental JSON/CSV merge under gitignored `artifacts/EXP-0011/`. | `experiments/run_exp0011.py` | Smoke test `tests/smoke/test_exp0011_card_and_repeatability.py`: card schema/status/fields check, `18`-condition group wiring check (`<= 3` SNN conditions/group), and deterministic `seed=101` repeatability digest with `replay_interval=10`. |
| **P2-13** | Only after owner card approval: update card `status: approved`, run `EXP-0011` groups (`<= 600 s`/group, `<= 1800 s` total), mark card `status: complete`, publish `experiments/reports/EXP-0011-*.md`, update `research/CLAIMS_LEDGER.yaml`, refresh manifest/checksums. | `experiments/cards/EXP-0011-*.yaml`, `experiments/reports/EXP-0011-*.md`, `research/CLAIMS_LEDGER.yaml` | Full suite: `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy neurogenesis tests`, `uv run pytest`, `EXP-0001..EXP-0010` repeatability checks intact, `sha256sum -c SHA256SUMS.txt` on LF blobs, zero tracked artifacts/secrets. |

### Key Implementation Risks & Backward-Compatibility Gates (`EXP-0001`–`EXP-0010`)
1. **Risk: Breaking `EXP-0001`–`EXP-0010` config hashes (`schema.py`).** *Gate:* `ExperimentConfig.to_dict()` MUST pop `memory["replay_interval"]` when `== 1` (mirroring `target_sync_steps == 0` and `context.mode == "none"`), verified by unit hash equality tests against M0–EXP-0010 defaults.
2. **Risk: Breaking legacy `1:1` replay or `MetaController` `replay_steps` control.** *Gate:* When `replay_interval == 1`, `(step_offset + env_steps + 1) % 1 == 0` triggers identically on every step; `EXP-0004`, `EXP-0005` (`MetaController`), `EXP-0008`, `EXP-0009`, and `EXP-0010` smoke/repeatability tests must remain bitwise unchanged.
3. **Risk: Coupling `target_sync_steps = 100` cadence shift with `replay_interval = 10`.** *Gate:* Because `1:10` replay produces fewer total TD updates per run (`~3,800` vs `~6,900`), `EXP-0011` includes both `live_td` (`0`) and `target_sync_steps = 100` arms under `replay_interval = 10` and logs `target_sync_count` and `replay_steps` verbatim.
4. **Risk: Under-rehearsal or outlier-seed variance (`Outcome C`) / SNN trunk drift (`Outcome B`).** *Gate:* Both negative outcomes are preregistered in the card; zero post-hoc hyperparameter tuning (`lr`, `replay_interval`, `target_sync_steps`) is permitted after viewing results.
