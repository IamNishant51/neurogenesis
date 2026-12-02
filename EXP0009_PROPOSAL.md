# NeuroGenesis EXP-0009 Proposal (`PROPOSED — PENDING OWNER APPROVAL`)

> **Status (`PROPOSED`):** **EXP-0008** is complete (`status: complete`) and merged into `main`. This document proposes **EXP-0009** (Phase 2 Task-IL per-task replay curation) and **does not implement code, run experiments, modify M0–M8 scope, or touch external Allen data**. Implementation requires explicit owner approval of [experiments/cards/EXP-0009-phase2-per-task-replay-curation.yaml](experiments/cards/EXP-0009-phase2-per-task-replay-curation.yaml).

---

## 1. Diagnosis of EXP-0008 Negative Findings (`OBSERVED` / `DERIVED`)

**EXP-0008** ([report](experiments/reports/EXP-0008-phase2-task-context-replay.md), [card](experiments/cards/EXP-0008-phase2-task-context-replay.yaml)) proved that 6D observation aliasing caused `tabular_q`'s replay collapse (`0.320` -> `1.000` completion and `0.8120` -> `0.0000` forgetting under `onehot_input`), **but rejected `H3b` for parametric learners (`linear_rate`, `snn_surrogate`)**. Two distinct bottlenecks remained visible in the observed matrices:

1. **Replay-induced head overwriting from stale/unfiltered transitions (Trunk-Free Evidence):**
   - `LinearRateLearner` in `mode="task_head"` has **strictly disjoint per-task weights (`_head_weights[0..2]`, `28` params/head, zero shared trunk)** (`neurogenesis/learners/baselines.py`).
   - With `no_memory`, `linear_rate_task_head` achieved **`0.0000 ± 0.000` forgetting** (`+0.0525` return, `0.573` completion): once a task phase ended, its head never changed.
   - Turning on `reservoir + task_balanced` replay (`replay_steps=1`, `capacity=450`) **introduced `0.6284 ± 0.481` forgetting** and dropped return/completion to **`-0.2173` / `0.453`** (`seed=101` Task 1 `0.86 -> -0.044`, `seed=104` Task 0 `0.748 -> -0.048` and Task 1 `0.848 -> -1.0`, `seed=105` Task 0 `0.52 -> -1.0`).
   - *Root mechanism in code (`memory.py`, `continual.py`, `baselines.py`):* `EpisodicMemory` appends every online transition from episodes `0..34` (including early exploratory wall-bumps/dead-ends) and Vitter `reservoir` retains those early samples indefinitely alongside shrinking Task 0/1 slot shares during Phases 2–3. Replaying ~2,702 off-policy uniform-buffer transitions onto low-capacity linear/SNN heads via live semi-gradient TD(0) (`Q_live(next_obs)` without curation or target stabilization) shifts learned decision boundaries off the solved trajectory — **even when heads share zero parameters**. Note that `tabular_q_onehot` avoided this (`0.0000` forgetting) because table entries do not share weights across states within a task.
2. **Shared-trunk (`fc_in`) drift in `snn_surrogate` (Zero-Replay Evidence):**
   - Even with **`replay_steps=0` (`no_memory`)** and disjoint `task_head` readouts, `snn_surrogate_task_head_no_memory` still suffered **`0.3428 ± 0.465` forgetting** (`-0.2483` return, `0.413` completion; e.g., `seed=101` Task 0 `0.852 -> -0.640`, `seed=103` `0.832 -> -1.0`).
   - *Root mechanism in code (`snn.py`):* `fc_in` (`6 -> 32`, `224` params) and its Adam moments are shared across tasks, so Phase 2/3 gradients alter hidden LIF spike rates consumed by frozen Task 0 head weights. Adding `reservoir + task_balanced` replay worsened `snn_surrogate_task_head` forgetting further (`0.3428 -> 0.4664`) and dropped `snn_surrogate_onehot` completion (`0.480 -> 0.360`).

---

## 2. Recommended Primary Mechanism for EXP-0009

**Primary Mechanism:** **Task-partitioned recent transition curation (`eviction_policy="per_task_fifo"` inside `EpisodicMemory`, zero learner changes).**

### How it works & why it cleanly separates Cause 1 from Cause 2
- Inside `EpisodicMemory` (`capacity = 450`), instead of global Vitter `reservoir` (which freezes early `ep=0..15` exploratory garbage and lets later tasks randomly starve earlier tasks), **`per_task_fifo` dynamically caps each currently-seen `task_id` at `capacity // len(seen_tasks)`** (with deterministic remainder allocation and strict zero knowledge of unseen future tasks), always evicting the **oldest** record in an over-quota task bucket first.
  - Phase 1 (1 task seen): keeps the most recent `450` steps of Task 0.
  - Phase 2 (2 tasks seen): trims oldest records to keep the most recent `225` steps per task.
  - Phase 3 (3 tasks seen): keeps the **most recent `150` converged steps per task** (`450` total), replacing early exploratory noise with late-phase trajectories.
- **Why this is the smallest decisive experiment:**
  1. **Minimal diff, zero confound:** Touches only `schema.py` + `memory.py` (one new `eviction_policy` option). Adds **zero network parameters**, **zero changes to LIF/surrogate/TD updates**, and **zero wall-clock penalty per run**.
  2. **Clean 2-cause separation using `linear_rate_task_head` vs `snn_surrogate_task_head`:**
     - **`linear_rate_task_head` (zero shared trunk)** isolates Cause 1 purely: if `per_task_fifo` drops forgetting from `0.6284` toward `<= 0.15`, stale early reservoir transitions were driving head overwriting. If `linear_rate_task_head` *still* forgets `> 0.15`, transition age alone is falsified and moving live `Q_live` TD(0) targets (`target_network` needed) are cleanly implicated before any trunk intervention.
     - **`snn_surrogate_task_head` (shared `fc_in` trunk)** against `snn_surrogate_task_head_no_memory` (`0.3428` trunk-drift baseline) measures whether clean recent replay reduces SNN forgetting/raises completion — or, if `linear_rate_task_head` recovers while `snn_surrogate_task_head` stays `< 0.70` / `>= 0.25` forgetting, proves **shared `fc_in` trunk interference** in isolation.
- **Why other mechanisms wait (or serve strictly as controls):**
  - **Shared-trunk regularization / `fc_in` freezing (Cause 2):** Should **wait**. Adding trunk constraints before fixing replay would leave `linear_rate_task_head` broken (`0.6284` forgetting) and mix noisy early-buffer replay gradients with trunk penalties, making outcomes uninterpretable. Here, `snn_surrogate_task_head_no_memory` and `linear_rate_task_head` serve cleanly as controls.
  - **Delayed target Q-networks (`target_sync_steps`):** Larger multi-file change (`baselines.py`, `snn.py`, `continual.py`, checkpoints) where syncing a shared-trunk `target_network` on SNN would still couple `fc_in` drift with target staleness. Wait unless `EXP-0009` falsifies `per_task_fifo` on `linear_rate_task_head`.

---

## 3. Preregistered Card Summary & Compute Budget Calibration

Full specification: [experiments/cards/EXP-0009-phase2-per-task-replay-curation.yaml](experiments/cards/EXP-0009-phase2-per-task-replay-curation.yaml) (`status: proposed`, `owner_approval: "pending"`).

- **Task-IL Scope Guardrail:** All conditioned runs expose only the opaque discrete `task_id` index (`0, 1, 2`) at phase/probe switches — **strictly Task-IL** (never claiming Domain-IL or zero-shot unseen-task transfer).
- **Conditions (`15` conditions × `5` seeds `[101..105]` = `75` runs + scratch + repeatability):** `random_no_memory`, `tabular_q_onehot` (`reservoir` vs `per_task_fifo`), `linear_rate_task_head` & `linear_rate_onehot` (`no_memory`, `reservoir`, `per_task_fifo`), and `snn_surrogate_task_head` & `snn_surrogate_onehot` (`no_memory`, `reservoir`, `per_task_fifo`). (`snn_fixed` and `context=none` baselines stay locked at `EXP-0004` / `EXP-0008` to cut SNN batch cost.)
- **Matched Budgets & Parameter Disclosure:** `35` train eps/phase, `5` `split="test"` eval eps/task, `capacity=450`, `replay_policy="task_balanced"`, `replay_steps=1`, frozen learning rates (`0.25` tabular / `0.1` linear / `0.01` SNN). `per_task_fifo` adds **0 parameters** (`linear_rate`: `40`/`84`, `snn_surrogate`: `452`/`620`).
- **Realistic Compute Budget (`EXP-0008` Calibration):** `EXP-0008` ran **1281.221 s** against an under-sized `1200 s` ceiling (`7` SNN conditions + `2` repeatability pairs on single-threaded CPU workers). `EXP-0009` trims to `6` SNN conditions, sets a realistic **`1800 s` aggregate wall-clock ceiling**, and requires `--group {fast,snn_onehot,snn_task_head,repeatability,all}` CLI batch splitting so each stage runs `<= 600 s`.
- **Leakage, Exclusion & Success/Failure Rules:** Strict `split == "train"` enforcement, zero unseen-task count leakage, zero external Allen data, zero run exclusions except NaN/Inf/leakage/crash, plus explicit gates separating `trunk_free_replay_gate` (`linear_rate_task_head` `mean_forgetting <= 0.15`), full SNN `H3c` support (`>= 0.70` completion and `>= 0.25` forgetting drop), Outcome B (`trunk_drift` isolated), and Outcome C (`transition-age` falsified).

---

## 4. Small Implementation Plan (`NOT IMPLEMENTED — AWAITING APPROVAL`)

| Step | Scope | Likely Files to Change | Required Tests |
|---|---|---|---|
| **P2-05** | Add `"per_task_fifo"` to `EvictionPolicy` & `MemoryConfig`; implement dynamic equal-per-seen-task FIFO eviction in `EpisodicMemory` (no future-task leakage) and unit validation. | `neurogenesis/config/schema.py`, `neurogenesis/memory.py` | `tests/unit/test_episodic_memory.py` (equal-quota FIFO balancing as `k=1->2->3` seen tasks, capacity `<= 450`, `split="train"` enforcement, deterministic `to_dict`/`from_dict`, unchanged `"fifo"`/`"reservoir"` hashes/behavior). |
| **P2-06** | Add `experiments/run_exp0009.py` supporting `--group {fast,snn_onehot,snn_task_head,repeatability,all}` batch splitting + incremental JSON/CSV merge under `artifacts/EXP-0009/`. | `experiments/run_exp0009.py` | `tests/smoke/test_exp0009_card_and_repeatability.py` (`EXP-0009` card status/fields check + deterministic `seed=101` repeatability digest check with `per_task_fifo`). |
| **P2-07** | Only after owner card approval: run `EXP-0009` (split groups or full batch `<= 1800s`), write `experiments/reports/EXP-0009-phase2-per-task-replay-curation.md`, update `research/CLAIMS_LEDGER.yaml`. | `experiments/cards/EXP-0009-*.yaml`, `experiments/reports/EXP-0009-*.md`, `research/CLAIMS_LEDGER.yaml` | Full suite (`ruff format --check .`, `ruff check .`, `mypy neurogenesis tests`, `pytest`, `SHA256SUMS.txt` verification). |

### Risks & Backward-Compatibility Gates (`EXP-0001`–`EXP-0008`)
1. **Risk: Backward drift on M0–M7 / EXP-0008 (`fifo`, `reservoir`, `context.mode="none"`).** *Gate:* Existing defaults (`eviction_policy="fifo"`, `context.mode="none"`), config hashes, `MemoryConfig` serialization, and `test_exp0001..0008` repeatability tests must remain 100% bitwise identical (`per_task_fifo` activates only when explicitly configured).
2. **Risk: Implicit future-curriculum leakage in `per_task_fifo`.** *Gate:* Cap per task strictly from `len(active_buckets)` already in memory (`capacity // len(buckets)`), verified by unit test checking that identical Phase 1 trajectories behave identically regardless of whether Phase 2/3 ever exist.
3. **Risk: Over-eviction reducing per-task diversity (`150` steps in Phase 3).** *Gate:* Log `per_task_memory_counts` and `evicted_count` verbatim alongside `return_matrix` and `mean_forgetting` so any diversity starvation is directly observable.
4. **Risk: Stale live TD(0) targets (`Outcome C`) or SNN trunk drift (`Outcome B`).** *Gate:* Both negative patterns are preregistered in the card as reportable falsifications — **zero post-hoc hyperparameter tuning** allowed after seeing `EXP-0009` outputs.
