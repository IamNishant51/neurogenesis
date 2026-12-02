# NeuroGenesis Phase 2 Proposal (`PROPOSED — PENDING OWNER APPROVAL`)

> **Status (`HYPOTHESIS` / UNAPPROVED PROPOSAL):** **M0–M7** (`T000`–`T072` in [TASKS.md](TASKS.md)) and final close-out (`FINAL_REPORT.md`) are complete and merged on `main`. This document proposes a single narrow **Phase 2** follow-up grounded directly in observed `EXP-0001`–`EXP-0007` evidence. **No Phase 2 code has been implemented, no new milestone (`M8`) has been created, and no task is approved or marked complete without explicit owner approval.**

---

## 1. Review of the Four Future Directions (`FINAL_REPORT.md` §7)

| Direction | Blocker Targeted (`OBSERVED`) | Minimal Change Footprint | Key Dependencies / Unknowns | Verdict |
|---|---|---|---|---|
| **1. Adapting LIF (`LIF-ASC` / GLIF Level 3)** | `EXP-0006`: deterministic `LIFCell` produced `adaptation = 0.0` vs biological `spiny` up to `0.289`, worsened `spiny` $f\text{--}I$ slope error (`0.1670 -> 0.4205 Hz/pA`), and failed to improve sweep-rate MAE (`12.13 -> 12.35 Hz`). | Medium (`neurogenesis/learners/lif.py`, `schema.py`, M6 calibration runner); adds spike-triggered afterhyperpolarization state and decay params. | Allen summary JSON (`AllenCellRecord`) lacks full spike-train NWB waveforms and GLIF ASC constants; risks tuning against an unsplit `n=12` set without solving *any* continual-learning RL blocker (`EXP-0001`–`0005`). | **Wait** |
| **2. Task-context separation for continual replay** | `EXP-0004` / `EXP-0005` / `EXP-0007`: 6D `GridWorld` observations `(x_norm, y_norm, blocked_*)` omit task identity. Off-task `reservoir+task_balanced` replay **hurt `tabular_q` (`+0.4765 -> -0.4392`, forgetting `0.4948 -> 0.8120`)**, kept `snn_surrogate` forgetting high (`1.0492 ± 0.569`), and left `linear_rate` at `0.5288` forgetting despite `snn_surrogate` already reaching `91.0%` (`+0.58728`) on single tasks (`EXP-0001`). | **Small:** `TaskSpec.task_id` and `MemoryRecord.task_id` already exist (`continual.py`, `memory.py`). Adding explicit discrete task-context conditioning (`onehot_input` / per-task readout `task_head`) touches schema, policy wrapper/learners, and `continual.py` only, with **zero external data** and **zero changes to LIF/STDP physics**. | Requires explicit reporting of parameter overhead and clear separation between Task-IL (known discrete `task_id`) and un-cued generalization. | **Recommend (Primary)** |
| **3. Denser local credit assignment / surrogate-eligibility hybrids** | `EXP-0002`–`EXP-0005`, `EXP-0007`: `snn_rstdp` stayed at or below random (`-0.97404` / `2.0%` in `EXP-0002`; `0.093` with replay in `EXP-0004`; `0.296` in `EXP-0007`), and `snn_stdp` diverged on `5/5` seeds (`4.76x` L2 growth). | Medium–Large (`plasticity.py`, `snn.py`, `schema.py`): needs a denser critic/advantage signal, weight normalization/multiplicative bounds, and new stability checks. | Larger hyperparameter search surface; even if single-task learning improved, continual replay would still suffer `EXP-0004` goal aliasing until Direction 2 fixes continual state separation. | **Wait** |
| **4. Validation-gated meta-plasticity on harder benchmarks** | `EXP-0005`: sliding-train `MetaController` suffered `22%–45%` rollbacks at task switches, did not beat frozen `linear_rate`, and `random_reference` reached `0.587` completion on `5x5` procedural layouts. | Large (`curriculum.py`, `meta.py`, `continual.py`, `evolution.py`): couples new harder maze benchmarks, validation-rollout loops, and meta-controller gating simultaneously. | Entangles benchmark difficulty redesign with meta-plasticity and unfixed continual aliasing/R-STDP blockers; violates one-mechanism-at-a-time discipline. | **Wait** |

---

## 2. Primary Recommendation & Rationale

**Primary Phase 2 Direction: Task-context separation for continual replay.**

### Why this is the smallest testable fix for a proven blocker
1. **Fixes a direct mathematical confound before inventing new plasticity:** In `EXP-0001`, `tabular_q` (`97.6%`) and `snn_surrogate` (`91.0%`) proved they can already solve single 5x5 `GridWorld` tasks reliably. In `EXP-0004`, turning on `reservoir+task_balanced` replay *dropped* `tabular_q` from `+0.4765` to `-0.4392` because `(x_norm, y_norm, blocked_*)` is identical across `task_a_southeast` (`goal=(4,4)`), `task_b_northeast` (`goal=(4,0)`), and `task_c_center_wall` (`goal=(4,2)`). Replaying contradictory Q-targets onto shared observations makes low forgetting impossible even for a lossless learner (`DERIVED` from `EXP-0004`).
2. **Smallest surface area & zero external data risk:** `MemoryRecord` (`neurogenesis/memory.py`) already stores `task_id`, and `neurogenesis/experiments/continual.py` already tracks `task.task_id` in both `_train_phase` and `_evaluate_task`. Conditioning learners cleanly on discrete `task_id` (`onehot_input` vs per-task readout `task_head` vs existing context-free `none`) requires **zero new dependencies**, **zero changes to `LIFCell`**, **zero changes to `GridWorld` observations for baseline parity**, and **zero external neuroscience downloads**.
3. **Clean falsifiability of H3:** Once task aliasing is removed, running the exact `EXP-0004` 3-task protocol isolates whether `reservoir+task_balanced` replay genuinely enables multi-task retention and positive transfer in `linear_rate` and `snn_surrogate` (or whether weight interference in the shared SNN hidden trunk still limits continual learning).

### Why the other three directions should wait
- **`LIF-ASC` / GLIF Level 3:** Answers a single-cell biophysical curve-fitting gap (`EXP-0006`), not a continual-learning bottleneck (`PROJECT_CHARTER.md` central question). Waiting avoids premature NWB waveform downloads or overfitting 12 mouse summary records before behavioral continual learning works cleanly.
- **Denser local credit assignment:** Higher algorithmic complexity (critic/advantage + stability normalization) that would still fail continual `EXP-0004`/`EXP-0005` replay if tested without task-context separation first.
- **Validation-gated meta-plasticity on harder benchmarks:** Requires fixing both base continual representation (Direction 2) and learning rule efficacy (Direction 3) before multi-timescale hyperparameter control (`H4`) and benchmark scaling can yield interpretable signal.

---

## 3. Draft Phase 2 Charter Addendum (`PROPOSED — PENDING OWNER APPROVAL`)

> Proposed addendum to [PROJECT_CHARTER.md](PROJECT_CHARTER.md). Does not take effect until explicitly approved by repository owner `IamNishant51`.

### 3.1 Phase 2 Objective & Hypothesis Extension
- **Phase 2 Scope (`P2-Scope`):** Evaluate controlled **task-context separation** (`none` vs `onehot_input` vs modular `task_head`) under NeuroGenesis's existing continual-learning protocol (`EXP-0004` 3-task sequential `5x5` `GridWorld` and matched replay/memory budgets) to distinguish true continual weight/replay interference from observation aliasing.
- **Refined Hypothesis (`H3b` — Context-Separated Replay):**
  - Under **Task-IL conditioning** (explicit opaque `task_id` index known at both training and test phase boundaries, without exposing goal coordinates or shortest-path hints), removing state aliasing will:
    1. Eliminate the `tabular_q` replay collapse observed in `EXP-0004` (`-0.4392` return -> near single-task/context-isolated `no_memory` retention);
    2. Reduce `mean_forgetting` and improve `average_final_return` / `average_final_completion` for shared-trunk `linear_rate` and `snn_surrogate` paired with `reservoir + task_balanced` replay relative to both context-free replay and context-separated `no_memory` ablations.
  - Conversely, if `snn_surrogate` with `onehot_input` or `task_head` and `reservoir_balanced` replay still fails to improve `average_final_completion` or lower `mean_forgetting` relative to `no_memory`, shared hidden-layer interference (not merely observation aliasing) is falsified as a bottleneck (`NEGATIVE` finding to be reported verbatim).

### 3.2 Explicit Phase 2 Non-Goals & Guardrails
- No external electrophysiology data (`M6` Allen subset) may be used to tune or initialize `GridWorld` learners.
- No changes to `LIFCell`, `snn_stdp`, `snn_rstdp`, `MetaController`, or `M7` self-modification/auto-promotion policies.
- Explicit disclosure: any condition receiving `task_id` operates under **Task-Incremental Learning (Task-IL)** assumptions rather than un-cued **Domain-IL**; zero-shot unseen-task transfer cannot rely on held-out `task_head` weights that were never trained, so `task_head` evaluation must explicitly distinguish familiar-task retention from unseen-task behavior.
- Owner approval gate: `EXP-0008` remains `status: proposed` / `owner_approval: pending` until `IamNishant51` approves both this addendum and the experiment card.

---

## 4. Preregistered Experiment Card Draft

The complete preregistered draft card lives at [experiments/cards/EXP-0008-phase2-task-context-replay.yaml](experiments/cards/EXP-0008-phase2-task-context-replay.yaml) (`status: proposed`, `owner_approval: pending`).

Summary of its preregistered controls:
- **Question:** Under the `EXP-0004` 3-task `5x5` sequential `GridWorld` benchmark (`35` eps/phase, `capacity=450`, `replay_steps=1`, seeds `101..105`), how do explicit `onehot_input` context and per-task `task_head` separation compare against existing `none` (6D context-free) across `tabular_q`, `linear_rate`, and `snn_surrogate` with vs without `reservoir + task_balanced` replay?
- **Success / Failure Decision Criteria (grounded in `EXP-0004` baseline dispersion):**
  - **Success (`H3b` supported for replay):** Context-separated `snn_surrogate` (`onehot_input` or `task_head`) + `reservoir_balanced` achieves `average_final_completion >= 0.70` and statistically lowers `mean_forgetting` by at least `>= 0.40` return units relative to both its own `no_memory` control and context-free `snn_surrogate_replay_reservoir_balanced` (`-0.4467`, forgetting `1.0492`), while `tabular_q` + `onehot_input` + replay avoids collapse (`average_final_completion >= 0.75`, vs `0.320` in `EXP-0004`) under matched environment/replay budgets.
  - **Negative / Falsification Outcome:** Protocol completes cleanly without NaN/leakage, yet `snn_surrogate` context-separated replay fails to beat context-separated `no_memory` or stays below `0.50` final completion (implying shared LIF representation instability/hyperparameter mismatch beyond goal aliasing).
  - **Protocol / Engineering Failure (invalidates run):** Any non-deterministic seed-101 digest mismatch, `split != "train"` record in `EpisodicMemory`, or wall-clock/budget breach.

---

## 5. Small Implementation Plan (`NOT IMPLEMENTED`)

| Task ID (Proposed) | Scope & Behavior | Likely Files to Touch | Required Tests |
|---|---|---|---|
| **P2-01** | Add typed `TaskContextConfig` (`mode: Literal["none", "onehot_input", "task_head"] = "none"`, `num_tasks: int = 3`) to `LearnerConfig` with strict validation and backward-compatible default `"none"`. | `neurogenesis/config/schema.py`, `neurogenesis/config/load.py` | Unit tests verifying defaults unchanged, invalid `mode` / `num_tasks < 1` rejected, config hashing deterministic. |
| **P2-02** | Support optional task-context conditioning in `continual.py` / `runner.py` (`set_task_context(task_index)` or deterministic input/head routing fed solely from `TaskSpec` index, stored in `MemoryRecord.task_id` / replay routing, strictly zero goal coords or test leaks). | `neurogenesis/experiments/continual.py`, `neurogenesis/learners/baselines.py`, `neurogenesis/learners/snn.py` | Unit tests for context vector shape, per-task head weight isolation across task switches, unchanged `mode="none"` numerical identity with M4, and replay routing correctness. |
| **P2-03** | Implement preregistered runner `experiments/run_exp0008.py` executing all `EXP-0008` conditions, logging exact parameter counts per condition, saving JSON/CSV/Markdown artifacts under `artifacts/EXP-0008/`. | `experiments/run_exp0008.py` | Smoke repeatability test (`tests/smoke/test_exp0008_card_and_repeatability.py`) verifying card YAML validity, identical `seed=101` digest, and `split="train"`-only memory enforcement. |
| **P2-04** | Run `EXP-0008` after owner card approval, publish `experiments/reports/EXP-0008-*.md`, update `research/CLAIMS_LEDGER.yaml` with `OBSERVED` positive or negative results. | `experiments/cards/EXP-0008-*.yaml`, `experiments/reports/EXP-0008-*.md`, `research/CLAIMS_LEDGER.yaml` | Full suite (`uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy neurogenesis tests`, `uv run pytest`). |

### Key Implementation Risks & Mitigations
1. **Risk: Confounding Task-IL with general transfer.** Adding `task_id` solves goal aliasing only when the environment/harness knows which task is active. *Mitigation:* Label all `EXP-0008` metrics explicitly as `Task-IL` (`task_id`-conditioned) and prohibit claims of un-cued Domain-IL or zero-shot unseen-task transfer.
2. **Risk: Unfair parameter-count advantage on `task_head`.** Per-task linear readouts (`3` heads vs `1` head) increase parameters vs `mode="none"`. *Mitigation:* Log exact `parameter_count` per condition and keep `onehot_input` (`+3` inputs = `+96` weights in `fc_in`) alongside `task_head` (`+264` weights in `fc_out` across 3 tasks) as distinct controlled comparisons against single-task matched baselines.
3. **Risk: Backward-compatibility regression in existing M0–M7 baselines.** *Mitigation:* Default `context.mode = "none"` must leave every existing `EXP-0001`–`EXP-0007` codepath, config hash, and test output bitwise identical.
4. **Risk: Replay staleness/step budget inflation.** *Mitigation:* Keep `replay_steps=1`, `capacity=450`, `episodes_per_phase=35`, and `eval_episodes=5` identical to `EXP-0004`, logging exact `total_env_steps`, `replay_steps`, and `wall_clock_sec`.
