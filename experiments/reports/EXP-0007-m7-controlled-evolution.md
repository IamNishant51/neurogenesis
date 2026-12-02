# EXP-0007: M7 Controlled Candidate Evolution & Regression Gate Evaluation

## Research Question and Hypothesis

We tested whether the M7 controlled evolution pipeline runs bounded configuration candidates in credential-free, network-disabled isolated subprocesses, computes held-out metrics independently from candidate checkpoints against a frozen incumbent and random floor, rejects regressive candidates, and avoids autonomous promotion or source modification.

Preregistered hypotheses:
1. `cand-rstdp-ablation` (switching frozen `linear_rate` to `snn_rstdp`) would fail baseline/regression gates and be marked `rejected`.
2. `cand-rate-replay-lr` (mutating `learning_rate: 0.05 -> 0.15`, `epsilon: 0.25 -> 0.05`, `replay_steps: 0 -> 2`) was hypothesized to pass gates and reach `proposed` without promotion.
3. Same-seed evaluation (`seed=101`) would reproduce identical config hashes, transition digests, and metrics.

## Configuration and Controls

- **Frozen incumbent (`incumbent-m7-baseline`):** `linear_rate`, `learning_rate=0.05`, `discount=0.95`, `epsilon=0.25`, `MemoryConfig(capacity=192, eviction_policy="reservoir", replay_policy="task_balanced", replay_steps=0)`. Config hash: `1283e13c251e1289464ee0ed272aeae39329ff4def7695690a62328c003903c5`.
- **Train split inside isolated worker:** `default_continual_tasks()` (`3` 5x5 tasks, `20` episodes/phase, `split="train"` only). Held-out tasks and promotion ledger were never passed to worker `job.json`.
- **Independent test evaluation:** `default_continual_tasks()` (`split="test"`, `3` eval episodes/task) + `generate_heldout_eval_tasks(3, base_seed=9000, split="test")`.
- **Seeds:** `[101, 102, 103]` plus duplicate run on `seed=101` (`artifacts/EXP-0007/repeat_check/`).

## Observed Results (`artifacts/EXP-0007/summary.json`)

| Condition | Mean Final Return (std) | Mean Final Completion (std) | Incumbent Mean Completion | Random Completion Floor | Gate Outcomes (`101, 102, 103`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `frozen_incumbent` | `-0.155556` | `0.518519` | `0.518519` | `0.185185` | Frozen baseline (`1.32-1.44 s`) |
| `cand-rstdp-ablation` | `-0.586667` (`0.408961`) | `0.296296` (`0.279624`) | `0.518519` | `0.185185` | `rejected`, `rejected`, `rejected` |
| `cand-rate-replay-lr` | `-0.818518` (`0.314335`) | `0.111111` (`0.192450`) | `0.518519` | `0.185185` | `rejected`, `rejected`, `rejected` |

### Key Findings and Negative Results (Observed)

- **Hypothesis 1 confirmed (`cand-rstdp-ablation` rejected on 3/3 seeds):** Mean completion (`0.296296`) underperformed the frozen incumbent (`0.518519`), failing completion/return/held-out regression gates on seeds `102` and `103`, and also exceeded the `3.0x` wall-clock budget ratio on all 3 seeds (`6.42-6.90 s` vs `1.35-1.44 s`).
- **Hypothesis 2 falsified (honest negative result — `cand-rate-replay-lr` rejected on 3/3 seeds):** Increasing `learning_rate` to `0.15`, lowering `epsilon` to `0.05`, and enabling `replay_steps=2` over 20-episode continual phases hurt retention severely (`0.111111` mean completion vs `0.518519` incumbent; `mean_forgetting` reached `0.93` on seed `101` and `0.703333` on seed `103`). Both candidates were cleanly recorded as `rejected`.
- **Incumbent freeze & no auto-promotion (`OBSERVED`):** `active_incumbent_id` (`incumbent-m7-baseline`) and `active_incumbent_hash` (`1283e13c...3903c5`) remained unchanged in `artifacts/EXP-0007/promotion_ledger.yaml`.
- **Same-seed repeatability (`OBSERVED`):** Both candidates showed `identical_return: true`, `identical_completion: true`, `identical_transition_digest: true`, and `identical_config_hash: true` on duplicate `seed=101` runs.

## Limitations and Non-Claims

- No M6 biological electrophysiology data was used anywhere in M7 candidate mutations or evaluations.
- This evaluates bounded configuration mutations on small synthetic 5x5 GridWorlds only; it does not demonstrate autonomous architecture search, source-code self-improvement, or open-ended learning.
- Because both preregistered candidates regressed against the stronger frozen `linear_rate` baseline under 20-episode continual training, the positive `proposed` gate path without promotion is additionally verified via deterministic smoke tests (`tests/smoke/test_exp0007_m7_smoke.py`) starting from a deliberately constrained baseline.

## Reproduction

```bash
uv run python -m experiments.run_exp0007
```
