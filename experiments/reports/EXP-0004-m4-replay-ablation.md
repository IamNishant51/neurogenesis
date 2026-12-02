# EXP-0004: M4 Episodic Memory and Replay Continual-Learning Ablation

## Research Question and Hypothesis

Across a 3-task sequential 5x5 GridWorld continual-learning benchmark (`task_a_southeast -> task_b_northeast -> task_c_center_wall`) with matched per-phase budgets (35 episodes/phase across 5 seeds) and bounded memory (`capacity = 450` transitions), we evaluate **no-memory**, **memory-without-replay**, **FIFO + uniform replay**, and **reservoir + task-balanced replay** across applicable M3 learners (`tabular_q`, `linear_rate`, `snn_rstdp`, `snn_surrogate`, `snn_surrogate_lp`) alongside `random` and `snn_fixed` reference baselines (`experiments/cards/EXP-0004-m4-replay-ablation.yaml`).

Carrying forward `EXP-0002` and `EXP-0003` findings, we preregistered four expectations: (1) storing memory without replay incurs only byte/serialization cost with identical learning dynamics; (2) naive off-task replay on learners without task identifiers in observations can induce interference; (3) on shared-weight learners, `reservoir + task_balanced` retains older tasks inside bounded capacity better than `FIFO` once `total_seen > capacity`, at the cost of extra replay updates and wall-clock time; and (4) bounded replay alone will not rescue sparse-reward local R-STDP.

## Task Sequence, Splits, and Budgets

- **Sequential tasks (`Observation=6 floats`, `Actions=4`):**
  1. `task_a_southeast`: `start=(0,0)`, `goal=(4,4)`, `obstacles=((1,1),(2,2),(3,1))`
  2. `task_b_northeast`: `start=(0,4)`, `goal=(4,0)`, `obstacles=((1,3),(2,2),(3,3))`
  3. `task_c_center_wall`: `start=(0,2)`, `goal=(4,2)`, `obstacles=((2,0),(2,1),(2,2),(2,3))`
- **Split isolation:** Training and replay buffers (`schema_version=2`, `capacity=450`) accept `split="train"` records only. After Phase 0 and each training phase $p \in \{1, 2, 3\}$, all 3 tasks are evaluated for 5 episodes on held-out `split="test"` seeds (`eval_episodes=5`) with updates, memory writes, replay, and RNG mutation disabled. Matched from-scratch single-task baselines run 35 training episodes per task under the same learner and memory config.
- **Seeds & budgets:** `seeds = [101, 102, 103, 104, 105]`, `20` conditions (`100` runs total, `replay_steps=1` when enabled, CPU-only with `torch.set_num_threads(1)` across 5 seed workers). Formal formulas for $\overline{R}_K$, $F_j$, $FT^{(0)}_j$, and $T^{\text{scratch}}_j$ are defined in `experiments/METRICS.md`.

## Results Across 5 Seeds (Mean ± Std; Held-Out Split=`test`)

| Condition | Final Return ($\overline{R}_3$) | Completion ($\overline{C}_3$) | Forgetting ($\overline{F}$) | Transfer vs Scratch ($\overline{T}^{\text{scratch}}$) | Bytes Stored | Replay Steps | Env Steps | Wall Clock (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_no_memory` | -0.7285 ± 0.1546 | 0.200 ± 0.115 | 0.0000 ± 0.000 | 0.0000 ± 0.000 | 0 | 0 | 4950.6 | 0.10 |
| `snn_fixed_no_memory` | -0.7600 ± 0.2550 | 0.147 ± 0.152 | 0.0000 ± 0.000 | 0.0000 ± 0.000 | 0 | 0 | 4851.2 | 20.79 |
| `tabular_q_no_memory` | **0.4765 ± 0.3250** | **0.813 ± 0.173** | 0.4948 ± 0.453 | -0.0064 ± 0.151 | 0 | 0 | 2098.2 | 0.31 |
| `tabular_q_memory_no_replay` | 0.4765 ± 0.3250 | 0.813 ± 0.173 | 0.4948 ± 0.453 | -0.0064 ± 0.151 | 135,450 | 0 | 2098.2 | 0.13 |
| `tabular_q_replay_fifo_uniform` | 0.3360 ± 0.2005 | 0.760 ± 0.101 | 0.3812 ± 0.211 | -0.3792 ± 0.404 | 135,485 | 2485.8 | 2485.8 | 0.23 |
| `tabular_q_replay_reservoir_balanced` | -0.4392 ± 0.3347 | 0.320 ± 0.197 | 0.8120 ± 0.180 | -1.1060 ± 0.403 | 134,161 | 3420.0 | 3420.0 | 0.49 |
| `linear_rate_no_memory` | -0.4968 ± 0.5172 | 0.280 ± 0.284 | 0.8912 ± 0.660 | -0.0744 ± 0.760 | 0 | 0 | 2717.6 | 0.21 |
| `linear_rate_memory_no_replay` | -0.4968 ± 0.5172 | 0.280 ± 0.284 | 0.8912 ± 0.660 | -0.0744 ± 0.760 | 136,016 | 0 | 2717.6 | 0.33 |
| `linear_rate_replay_fifo_uniform` | -0.1387 ± 0.5497 | 0.467 ± 0.298 | 0.6640 ± 0.405 | 0.3416 ± 0.861 | 135,815 | 2519.0 | 2519.0 | 0.36 |
| `linear_rate_replay_reservoir_balanced` | **-0.1293 ± 0.5581** | **0.480 ± 0.311** | **0.5288 ± 0.544** | **0.3700 ± 0.939** | 134,195 | 2986.6 | 2986.6 | 0.50 |
| `snn_rstdp_no_memory` | -0.8325 ± 0.2498 | 0.120 ± 0.179 | 0.0596 ± 0.266 | 0.0000 ± 0.000 | 0 | 0 | 4860.2 | 49.34 |
| `snn_rstdp_memory_no_replay` | -0.8325 ± 0.2498 | 0.120 ± 0.179 | 0.0596 ± 0.266 | 0.0000 ± 0.000 | 135,626 | 0 | 4860.2 | 51.48 |
| `snn_rstdp_replay_reservoir_balanced` | -0.8688 ± 0.2020 | 0.093 ± 0.146 | 0.3172 ± 0.394 | -0.1080 ± 0.241 | 134,162 | 4788.2 | 4788.2 | 92.05 |
| `snn_surrogate_no_memory` | -0.4547 ± 0.7390 | 0.307 ± 0.404 | 0.7408 ± 1.290 | 0.0756 ± 0.411 | 0 | 0 | 3411.2 | 51.01 |
| `snn_surrogate_memory_no_replay` | -0.4547 ± 0.7390 | 0.307 ± 0.404 | 0.7408 ± 1.290 | 0.0756 ± 0.411 | 135,910 | 0 | 3411.2 | 54.36 |
| `snn_surrogate_replay_fifo_uniform` | -0.6091 ± 0.4901 | 0.240 ± 0.289 | 1.2760 ± 0.407 | 0.3360 ± 0.558 | 135,911 | 3104.4 | 3104.4 | 83.38 |
| `snn_surrogate_replay_reservoir_balanced` | -0.4467 ± 0.6549 | **0.333 ± 0.377** | 1.0492 ± 0.569 | 0.2700 ± 0.846 | 134,468 | 2804.4 | 2804.4 | 65.01 |
| `snn_surrogate_lp_no_memory` | -0.7723 ± 0.3134 | 0.147 ± 0.202 | 1.5104 ± 0.448 | 0.1744 ± 0.417 | 0 | 0 | 3697.6 | 50.15 |
| `snn_surrogate_lp_memory_no_replay` | -0.7723 ± 0.3134 | 0.147 ± 0.202 | 1.5104 ± 0.448 | 0.1744 ± 0.417 | 135,754 | 0 | 3697.6 | 43.89 |
| `snn_surrogate_lp_replay_reservoir_balanced` | -0.6429 ± 0.2770 | 0.227 ± 0.180 | 0.8236 ± 0.704 | -0.1152 ± 0.499 | 134,544 | 3100.0 | 3100.0 | 34.77 |

## Repeatability Verification (Seed = 101)

Running `seed = 101` twice in a row reproduced identical metrics, memory sizes, replay step counts, and SHA-256 transition digests:
- `snn_surrogate_replay_fifo_uniform`: `average_final_return = -0.834667`, `mean_forgetting = 1.532`, `memory_bytes_stored = 135913`, `replay_steps = 3269`, `transition_digest = f8909c4b611902beb674a2b747f3bec88a9bf6ad9b6f99614e94d93c5ae85eb2`, `identical = true`.
- `snn_surrogate_replay_reservoir_balanced`: `average_final_return = 0.086667`, `mean_forgetting = 0.95`, `memory_bytes_stored = 134320`, `replay_steps = 2534`, `transition_digest = 85724d9dfe130db183876fb5310b3d9d8fe874ffe16678beb7bd3fe274d88d82`, `identical = true`.

## Honest Negative Results, Costs, and Interpretation

1. **Memory without replay (`replay_steps = 0`) is inert:** Storing up to 450 transitions (`135.5–136.0 KB` serialized JSON) without replay leaves final return, completion, forgetting, and transfer strictly unchanged relative to `no_memory` across all 5 learners.
2. **Replay hurt `tabular_q`:** Because GridWorld exposes 6D observations `(x_norm, y_norm, blocked_*)` without a task identifier, replaying old transitions from `task_a` (`goal=(4,4)`) or `task_b` (`goal=(4,0)`) during later phases overwrote Q-values at shared states. `reservoir+task_balanced` dropped `tabular_q` final return from `+0.4765` to `-0.4392` and transfer vs scratch from `-0.0064` to `-1.1060`.
3. **Replay helped `linear_rate`, was mixed on `snn_surrogate`, and failed to rescue `snn_rstdp`:**
   - On `linear_rate`, `reservoir+task_balanced` cut forgetting (`0.8912 -> 0.5288`), lifted final completion (`0.280 -> 0.480`), and improved transfer (`-0.0744 -> +0.3700`) at 2,986.6 replay updates and `+0.29s` wall-clock cost.
   - On `snn_surrogate`, `fifo_uniform` worsened return (`-0.4547 -> -0.6091`) and increased forgetting (`0.7408 -> 1.2760`) while increasing runtime (`51.01s -> 83.38s`). `reservoir_balanced` marginally improved completion (`0.307 -> 0.333`) and transfer (`+0.0756 -> +0.2700`), but mean forgetting remained high (`1.0492 ± 0.569`) at 2,804.4 replay steps (`65.01s`).
   - On `snn_surrogate_lp`, curiosity reduced clean continual performance (`-0.7723` vs `-0.4547` without curiosity); `reservoir_balanced` reduced forgetting (`1.5104 -> 0.8236`) and raised return (`-0.7723 -> -0.6429`, fewer total steps dropped runtime `50.15s -> 34.77s`), though it remained well below extrinsic `snn_surrogate` (`-0.4467`) and `tabular_q_no_memory` (`+0.4765`).
   - On `snn_rstdp`, sparse-reward local plasticity remained near the random floor (`0.120` -> `0.093` completion with replay) while nearly doubling wall-clock cost (`49.34s -> 92.05s`, `4,788.2` replay steps).

## Limitations and Non-Claims

- Synthetic 5x5 GridWorld observations omit task identifiers, creating state/goal aliasing across phases unless task context or compartmentalized heads are supplied.
- Only single-step transition replay (`replay_steps = 1`, `capacity = 450`) without prioritized surprise sampling or EWC/synaptic-consolidation penalties was evaluated; multi-step sequence replay or explicit consolidation belongs to future work (`M5+`).
- No external datasets were used (`AGENTS.md` / `TASKS.md` M6 boundary).

## Provenance and Reproduction

- Card: `experiments/cards/EXP-0004-m4-replay-ablation.yaml`
- Summary JSON (local artifact output): `artifacts/EXP-0004/comparison_summary.json`
- Reproduction command: `uv run python experiments/run_exp0004.py`
