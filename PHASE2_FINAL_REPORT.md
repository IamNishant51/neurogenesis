# NeuroGenesis — Phase 2 Final Close-Out Report (`EXP-0008`–`EXP-0013`)

> **Executive Verdict (`OBSERVED`):** Phase 2 (**EXP-0008** through **EXP-0013**, complete on `main` at `8bf4212`) set out to test whether removing 6D `GridWorld` goal aliasing (`EXP-0004`) via **Task-IL** (`task_id`-conditioned) context separation and minimal replay/stabilization mechanisms could enable `snn_surrogate` continual learning without catastrophic forgetting. **Two concrete mechanisms were proven on simpler baselines:** explicit `onehot_input` context eliminated `tabular_q` replay collapse (`1.000` completion, `0.0000` forgetting), and `1:10` replay cadence (`replay_interval = 10`) eliminated head-overwriting forgetting on trunk-free `linear_rate_task_head` (`0.0044` forgetting under `per_task_fifo`, `-0.0016` under `reservoir`). Deferring trunk slowdown until after Phase 0 (`post_phase0_trunk_lr_scale = 0.1`) also preserved un-replayed Phase-1 Task A acquisition (`+0.4632`). **However, all six Phase-2 SNN hypotheses (`H3b`–`H3g`) were falsified:** the preregistered SNN gate (`average_final_completion >= 0.70`, `mean_forgetting <= 0.15`, `average_final_return > 0.0`) **never passed in Phase 2**. Uniformly slowing the shared spiking trunk `fc_in` caused un-replayed Task A under-plasticity from step 0 (`EXP-0012`) and late-task (`task_c_center_wall`) under-plasticity when applied after Phase 0 (`EXP-0013`), leaving selective retention of earlier trunk features alongside new-task plasticity unsolved. All Phase-2 default hyperparameters remain unchanged (`MemoryConfig.replay_interval = 1`, `LearnerConfig.trunk_lr_scale = 1.0`, `LearnerConfig.post_phase0_trunk_lr_scale = 1.0`).

---

## 1. Phase 2 Scope & Protocol Summary

- **Benchmark (`EXP-0004` / `EXP-0008`–`EXP-0013`):** 3-task sequential `5x5` `GridWorld` (`task_a_southeast` -> `task_b_northeast` -> `task_c_center_wall`), `35` train episodes/phase, `5` held-out `split="test"` probe episodes/task after each phase (updates, memory writes, and RNG drift disabled), `EpisodicMemory` (`capacity = 450`, `split="train"` only), `replay_policy = "task_balanced"`, `replay_steps = 1` when triggered, `seeds = [101..105]`, CPU single-threaded (`torch.set_num_threads(1)`).
- **Task-IL Disclosure:** Conditioned learners (`onehot_input`, `task_head`) receive only the opaque discrete `task_id` index (`0, 1, 2`) at train and `split="test"` phase switches—never goal coordinates, obstacles, or shortest-path hints.
- **No External Data:** Zero Allen `VISp` (`M6`) data were used in Phase 2. No post-hoc tuning was performed; all hyperparameters (`learning_rate`: `0.25` tabular, `0.1` linear, `0.01` SNN; `discount = 0.95`; `epsilon = 0.1`) stayed locked to preregistered cards.

---

## 2. Phase 2 Results Summary (`EXP-0008`–`EXP-0013`, `OBSERVED`)

| Exp | Hypothesis | Mechanism Tested | Preregistered Gate | Observed Outcome | Key Numbers (`5` seeds, `split="test"`) | Report |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-0008** | `H3b`: Task-context separation rescues `tabular_q` and `snn_surrogate` / `linear_rate` replay | `onehot_input` & `task_head` vs `none` (`reservoir`, `interval=1`) | `tabular_q >= 0.75` comp; SNN `>= 0.70` comp & `>= 0.40` forget drop vs own `no_memory` and `none_replay` | **`H3b` REJECTED** (`tabular_q` passed; `snn` & `linear` failed) | `tabular_q_onehot+replay`: **`+0.8403` ret, `1.000` comp, `0.0000` forget** (vs `-0.4392 / 0.320 / 0.8120` `none`). `snn_task_head+replay`: `-0.2520 / 0.453 / 0.4664` (vs `0.3428` `no_memory`). `linear_task_head+replay`: `-0.2173 / 0.453 / 0.6284` (vs `0.0000` `no_memory`). | [Report](experiments/reports/EXP-0008-phase2-task-context-replay.md) |
| **EXP-0009** | `H3c`: Equal-seen-task recency curation fixes linear & SNN replay forgetting | `eviction_policy="per_task_fifo"` (`150/150/150` per task, `0` params) | `linear_task_head` `<= 0.15` forget & `>= 0.55` comp; SNN `>= 0.70` comp, `> 0` ret, `>= 0.25` forget drop | **`H3c` REJECTED** (`Outcome_C_transition_age_falsified`) | `tabular_q` parity: `+0.8107 / 0.987 / 0.0024`. `linear_task_head+per_task_fifo`: `-0.1352 / 0.493 / 0.4640` (`3/5` seeds forgot `0.718–0.832`). `snn_task_head+per_task_fifo`: `-0.1995 / 0.480 / 0.6932`; `onehot`: `-0.3344 / 0.400 / 0.9952`. | [Report](experiments/reports/EXP-0009-phase2-per-task-replay-curation.md) |
| **EXP-0010** | `H3d`: Delayed hard-synced target Q eliminates moving-target replay overwriting | `target_sync_steps=100` TD updates (`0` trainable params, frozen shadow weights) | `linear_task_head` `<= 0.15` forget & `>= 0.55` comp; SNN `>= 0.70` comp, `> 0` ret, `>= 0.25` forget drop | **`H3d` REJECTED** (`Outcome_C_target_sync_falsified`) | `linear_task_head+per_task_fifo+sync100`: `-0.0936 / 0.520 / 0.2284` (`2/5` seeds forgot `0.426–0.702`); `reservoir`: `-0.3112 / 0.400 / 0.5392`. Best SNN (`task_head+per_task_fifo+sync100`): `+0.0083 / 0.573 / 0.3232`. | [Report](experiments/reports/EXP-0010-phase2-target-q-stabilization.md) |
| **EXP-0011** | `H3e`: Sub-1:1 replay cadence (`1:10`) stops head overwriting and isolates SNN trunk drift | `MemoryConfig.replay_interval=10` (`~312–378` vs `~2,700–3,500` replay steps) | `linear_task_head` `<= 0.15` forget & `>= 0.55` comp; SNN `>= 0.70` comp, `> 0` ret, `>= 0.15` forget drop | **`H3e` REJECTED for SNN** (`Outcome_B_trunk_drift_isolated`; `trunk_free_replay_cadence_gate` **PASSED** on `3/4` linear arms) | `linear_task_head+interval10+live_td`: `per_task_fifo` **`+0.0989 / 0.600 / 0.0044`**; `reservoir` **`+0.0792 / 0.587 / -0.0016`**; `fifo+sync100`: `+0.0752 / 0.587 / 0.1196`. `snn_task_head+per_task_fifo+live_td+interval10`: `+0.0251 / 0.587 / -0.0356` (`< 0.70` comp). | [Report](experiments/reports/EXP-0011-phase2-replay-cadence-isolation.md) |
| **EXP-0012** | `H3f`: Step-0 slow trunk LR stabilizes shared `fc_in` without blocking Task B/C | `LearnerConfig.trunk_lr_scale=0.1` (`fc_in=0.001`, heads `0.01`, `interval=10`, `live_td`) | Linear & `tabular_q` controls pass; SNN `>= 0.70` comp, `<= 0.15` forget, `> 0` ret; Phase-1 Task A non-collapse | **`H3f` REJECTED** (`Outcome_C_trunk_under_plasticity` on `no_memory`) | `no_memory_trunk0_1` dropped $R_{1,0}$ by `+0.5704` (`+0.4632 -> -0.1072`) & `scratch_ab` (`+0.6428 -> -0.0020`). Primary `per_task_fifo+interval10+trunk0_1`: `+0.1005 / 0.640 / 0.1176` (`4/5` failed Task C). Aux non-gate `reservoir`: `+0.3237 / 0.787 / 0.1748` (`> 0.15` forget). | [Report](experiments/reports/EXP-0012-phase2-snn-trunk-stabilization.md) |
| **EXP-0013** | `H3g`: Post-Phase-0 trunk slowdown fixes Task A and separates consolidation x coverage | `LearnerConfig.post_phase0_trunk_lr_scale=0.1` (`1.0->0.1` vs `1.0->1.0` & `0.1->0.1`) x (`none`, `per_task_fifo`, `reservoir`) | Phase-0 gate (`<= 0.10` $R_{1,0}$ diff vs `trunk1_0`); SNN `>= 0.70` comp, `<= 0.15` forget, `> 0` ret | **`H3g` REJECTED** (`snn_h3g_phase0_gate` **PASSED**; `Outcome_C_late_task_under_plasticity` on both replay arms) | `no_memory_postp0`: **$R_{1,0}=+0.4632$ (`0.0000` diff)**, `+0.0504 / 0.587 / -0.0916` (`0/5` Task C). `per_task_fifo+postp0`: `-0.0683 / 0.520 / 0.0764` (Task C $R_{3,2}$ `-0.6592 -> -0.9536`). `reservoir+postp0`: `-0.1997 / 0.453 / 0.4392` (Task B $R_{2,1}$ `+0.7448 -> +0.4848`; `0/5` Task C). | [Report](experiments/reports/EXP-0013-phase2-trunk-consolidation-and-coverage.md) |

All Phase-2 repeatability checks (`seed=101` duplicate digests) passed bitwise identically across `EXP-0008`–`EXP-0013`.

---

## 3. What Worked (`OBSERVED`)

1. **Task-context separation (`onehot_input`) fixed `tabular_q` observation aliasing (`EXP-0008`):**
   - In `EXP-0004` / `EXP-0008` context-free (`none`) runs, `reservoir+task_balanced` replay collapsed `tabular_q` from `+0.4765` return (`0.813` completion) to **`-0.4392` return (`0.320` completion, `0.8120` forgetting)** because `(x_norm, y_norm, blocked_*)` observations collided across goals.
   - Adding opaque `onehot_input` raised `tabular_q_onehot_replay_reservoir_balanced` to **`+0.8403 ± 0.0097` return, `1.000 ± 0.000` completion, and `0.0000 ± 0.000` forgetting** (`EXP-0008`), passing `tabular_q_parity_gate` in every subsequent Phase-2 experiment (`EXP-0009`–`EXP-0013`, including `per_task_fifo` at `+0.8107 / 0.987 / 0.0024` in `EXP-0009`).
2. **`replay_interval = 10` removed trunk-free linear head forgetting (`EXP-0011`):**
   - Cutting replay cadence from `1:1` (`~2,702–3,533` replay updates) to `1:10` (`~312–378` replay updates, `0` added parameters) eliminated head overwriting on disjoint `linear_rate_task_head` (`84` params) under `live_td`:
     - `per_task_fifo + interval10 + live_td`: forgetting dropped **`0.4640 -> 0.0044 ± 0.0134`**, completion rose **`0.493 -> 0.600`**, and return rose **`-0.1352 -> +0.0989`**.
     - `reservoir + interval10 + live_td`: forgetting dropped **`0.6284 -> -0.0016 ± 0.1146`**, completion rose **`0.453 -> 0.587`**, and return rose **`-0.2173 -> +0.0792`**.
     - `per_task_fifo + interval10 + target_sync_steps=100`: forgetting dropped **`0.2284 -> 0.1196 ± 0.2402`**, completion **`0.587`**, return **`+0.0752`** (`3/4` `interval10` linear arms passed `trunk_free_replay_cadence_gate`; only `reservoir + target_sync_interval10` failed at `0.5112` forgetting).
   - On `snn_surrogate_task_head`, `per_task_fifo + live_td + interval10` reduced mean forgetting to **`-0.0356`** (`+0.0251` return), though completion remained `0.587 < 0.70`, isolating shared `fc_in` trunk drift (`Outcome B`).
3. **Phase-0 full-speed trunk learning preserved Task A acquisition (`EXP-0013`):**
   - Deferring the `0.1x` `fc_in` LR scale until after Phase 0 (`post_phase0_trunk_lr_scale = 0.1`) passed `snn_h3g_phase0_gate`: un-replayed `no_memory_postp0_trunk0_1` achieved Phase-1 Task A return **`R_{1,0} = +0.4632`**, matching unconsolidated `trunk1_0` (`+0.4632`, `abs_diff = 0.0000 <= 0.10`) and recovering the **`+0.5704 > +0.25`** drop seen under step-0 slow trunk `step0_trunk0_1` (`-0.1072`). It also improved `no_memory` overall metrics (`+0.0504` return, `0.587` completion, `-0.0916` forgetting vs `-0.2483 / 0.413 / 0.3428` for `trunk1_0`).

---

## 4. What Failed (`OBSERVED`)

1. **`per_task_fifo` transition curation failed the trunk-free linear gate (`EXP-0009`):**
   - Although `per_task_fifo` balanced final memory at `150.0 / 150.0 / 150.0` per task, `linear_rate_task_head` still failed `trunk_free_replay_gate` with **`0.4640 ± 0.425` forgetting (`> 0.15`)**, **`0.493` completion (`< 0.55`)**, and **`-0.1352` return** (`seeds 102, 104, 105` forgot `0.770, 0.832, 0.718`), while `snn_surrogate` forgetting worsened (`task_head`: `0.4664 -> 0.6932`; `onehot_input`: `0.6752 -> 0.9952`).
2. **Delayed target-Q sync (`target_sync_steps = 100`) improved but failed the linear gate (`EXP-0010`):**
   - Under `1:1` replay at `lr = 0.1`, `target_sync_steps = 100` cut `linear_rate_task_head + per_task_fifo` forgetting from `0.4640` to **`0.2284 ± 0.322` (`> 0.15`)** with **`0.520` completion (`< 0.55`)** and **`-0.0936` return** (`seeds 104/105` forgot `0.426/0.702`), and left `reservoir` at **`0.5392` forgetting / `0.400` completion**. Best `snn_surrogate` (`task_head + per_task_fifo + target_sync100`) reached `+0.0083` return, `0.573` completion, and `0.3232` forgetting (`snn_h3d_success_gate` failed).
3. **Step-0 trunk slowdown (`trunk_lr_scale = 0.1`) caused un-replayed Task A under-plasticity (`EXP-0012`):**
   - Scaling `fc_in` to `0.001` from step 0 without replay (`no_memory_trunk0_1`) dropped Phase-1 Task A return **`+0.4632 -> -0.1072`** (`drop = +0.5704 > 0.25`) and from-scratch Task A/B mean return **`+0.6428 -> -0.0020`**, triggering `Outcome_C_trunk_under_plasticity`.
   - With `per_task_fifo + interval10 + trunk0_1`, Task A was rescued via self-replay (`R_{1,0} = +0.7728`), clearing `mean_forgetting = 0.1176 <= 0.15` and `+0.1005` return, **but missing `>= 0.70` completion (`0.640`)** as `4/5` seeds failed `task_c_center_wall`. (Auxiliary non-gate `reservoir + interval10 + trunk0_1` reached `0.787` completion / `+0.3237` return, but exceeded the forgetting threshold at `0.1748 > 0.15`.)
4. **Post-Phase-0 trunk slowdown (`post_phase0_trunk_lr_scale = 0.1`) caused late-task under-plasticity (`EXP-0013`):**
   - Under `replay_interval = 10`, both primary `postp0_trunk0_1` arms dropped below matched unconsolidated `trunk1_0` and triggered `Outcome_C_late_task_under_plasticity`:
     - `per_task_fifo + postp0_trunk0_1`: **`0.520` completion (`< 0.587` `trunk1_0`)**, **`-0.0683` return**, `0.0764` forgetting; Task C $R_{3,2}$ dropped **`+0.2944 > 0.25`** (`-0.6592 -> -0.9536`, `0/5` Task C solved).
     - `reservoir + postp0_trunk0_1`: **`0.453` completion (`< 0.573` `trunk1_0` and `<< 0.787` `step0_trunk0_1`)**, **`-0.1997` return**, **`0.4392` forgetting**; Task B $R_{2,1}$ dropped **`+0.2600 > 0.25`** (`+0.7448 -> +0.4848`, `0/5` Task C solved).
5. **The SNN continual-learning gate never passed in Phase 2 (`OBSERVED`):**
   - Across all 6 Phase-2 experiments (`EXP-0008`–`EXP-0013`), no preregistered primary `snn_surrogate` condition jointly satisfied `average_final_completion >= 0.70`, `mean_forgetting <= 0.15`, and `average_final_return > 0.0`. Global scalar `fc_in` LR reduction after Phase 0 cannot protect Task A/B spiking trunk features while retaining sufficient plasticity on unused capacity for structurally distinct `task_c_center_wall` under a 35-episode budget.

---

## 5. Codebase Defaults Statement

The following configuration fields in [neurogenesis/config/schema.py](neurogenesis/config/schema.py) remain at their conservative, backward-compatible defaults:

- `MemoryConfig.replay_interval = 1`
- `LearnerConfig.trunk_lr_scale = 1.0`
- `LearnerConfig.post_phase0_trunk_lr_scale = 1.0`

**No default promotion is approved by this report.** Promoting any non-default setting requires a separate preregistered card that passes its success gate and receives explicit owner approval.

---

## 6. Limitations & Strict Non-Claims

- **Task-IL only:** Every conditioned learner receives explicit discrete `task_id` (`0, 1, 2`) at train and `split="test"` switches. Nothing in Phase 2 demonstrates un-cued **Domain-IL** or zero-shot unseen-task transfer.
- **Small synthetic scope:** Experiments evaluated deterministic `5x5` `GridWorld` (`task_a_southeast -> task_b_northeast -> task_c_center_wall`), `5` seeds (`101..105`), `35` train episodes/phase (`5` eval probes/task), `capacity = 450`, and single-threaded CPU execution.
- **No external biology calibration in Phase 2:** No Allen Cell Types (`M6`) data were used in `EXP-0008`–`EXP-0013`.
- **Non-claims:** Nothing in Phase 2 establishes biological memory consolidation, biological plausibility beyond documented `LIFCell` abstractions (`SCIENTIFIC_SCOPE.md`), general continual learning, AGI, sentience, or consciousness.

---

## 7. Future Directions (Proposals Only — Not Approved Work)

Every direction below is **unapproved** and requires a **new preregistered experiment card and explicit owner approval** before any implementation begins:

1. **Selective Phase-0 diagonal Fisher / EWC anchoring on `fc_in`:** Replace uniform post-Phase-0 LR decay with parameter-importance regularization on `fc_in` (`0.01` plasticity preserved on low-importance units for structurally novel late tasks such as `task_c_center_wall`). *Requires a new preregistered experiment card and owner approval before implementation.*
2. **Denser local credit assignment / normalized eligibility hybrids:** Address the Phase-1 local-plasticity failure (`snn_stdp` weight-norm runaway and `snn_rstdp` sparse-reward stagnation in `EXP-0002`–`EXP-0005`, `EXP-0007`) via denser critic/advantage signals or normalized multiplicative bounds. *Requires a new preregistered experiment card and owner approval before implementation.*
3. **Validation-gated meta-plasticity on harder, longer-horizon benchmarks:** Evaluate task-boundary-aware validation rollouts instead of sliding training episode returns (`EXP-0005` `22%–45%` phase-switch rollbacks) on procedural tasks where random completion is near `0%`. *Requires a new preregistered experiment card and owner approval before implementation.*
4. **`LIF-ASC` / GLIF Level 3 biophysical calibration follow-ups:** Test spike-triggered afterhyperpolarization currents on *Mus musculus* `VISp` slice recordings to address the `EXP-0006` `adaptation = 0.0` and `spiny` $f\text{--}I$ slope gaps. *Requires a new preregistered experiment card and owner approval before implementation.*

---

## 8. How to Reproduce

### Environment & Verification Gates

```powershell
uv sync --locked
uv run ruff format --check .
uv run ruff check .
uv run mypy neurogenesis tests
uv run pytest
```

Verify tracked file checksums against LF/git-blob bytes in `SHA256SUMS.txt` (on Linux/WSL/Git-LF checkouts, `sha256sum -c SHA256SUMS.txt`; on Windows with `core.autocrlf=true`, check git-blob bytes via `git cat-file blob HEAD:<path>`).

### Phase 2 Experiment Runners (`EXP-0008`–`EXP-0013`)

Outputs are written under gitignored `artifacts/EXP-0008/` through `artifacts/EXP-0013/`:

```powershell
# EXP-0008 (single full run)
uv run python experiments/run_exp0008.py

# EXP-0009 (<= 600 s/group)
uv run python experiments/run_exp0009.py --group fast
uv run python experiments/run_exp0009.py --group snn_task_head
uv run python experiments/run_exp0009.py --group snn_onehot
uv run python experiments/run_exp0009.py --group repeatability

# EXP-0010 (<= 600 s/group)
uv run python experiments/run_exp0010.py --group fast
uv run python experiments/run_exp0010.py --group snn_task_head_ctrl
uv run python experiments/run_exp0010.py --group snn_task_head_target
uv run python experiments/run_exp0010.py --group snn_onehot
uv run python experiments/run_exp0010.py --group repeatability

# EXP-0011 (<= 600 s/group)
uv run python experiments/run_exp0011.py --group fast
uv run python experiments/run_exp0011.py --group snn_task_head_ctrl
uv run python experiments/run_exp0011.py --group snn_task_head_interval10
uv run python experiments/run_exp0011.py --group snn_onehot_interval10
uv run python experiments/run_exp0011.py --group repeatability

# EXP-0012 (<= 600 s/group)
uv run python experiments/run_exp0012.py --group fast
uv run python experiments/run_exp0012.py --group snn_task_head_ctrl
uv run python experiments/run_exp0012.py --group snn_task_head_trunk_slow
uv run python experiments/run_exp0012.py --group snn_auxiliary_ablation
uv run python experiments/run_exp0012.py --group repeatability

# EXP-0013 (<= 600 s/group)
uv run python experiments/run_exp0013.py --group fast
uv run python experiments/run_exp0013.py --group snn_unconsolidated_ctrl
uv run python experiments/run_exp0013.py --group snn_step0_slow_ctrl
uv run python experiments/run_exp0013.py --group snn_post_phase0_consolidation
uv run python experiments/run_exp0013.py --group repeatability
```
