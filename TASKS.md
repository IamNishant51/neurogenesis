# Ordered Agent Task Backlog

Agents must work on the first unblocked task only. Mark an item complete only with evidence in the relevant commit/experiment report.

## M0 — Reproducible research skeleton

- [x] T000 Read all mandatory documents and report a one-page implementation plan; no code changes in this task. (`implementation/M0_PLAN.md`)
- [x] T001 Inspect available Python, GPU, OS and package tooling; record versions without exposing secrets. (`implementation/ENVIRONMENT_BASELINE.md`)
- [x] T002 Initialize a `uv` Python project with an importable `neurogenesis` package and dev dependencies. (`pyproject.toml`, `uv.lock`, `neurogenesis/__init__.py`)
- [x] T003 Add config schema, run manifest schema, seed utility and structured logger. (`neurogenesis/config/`, `neurogenesis/experiments/`)
- [x] T004 Add a deterministic toy grid-world with documented observation/action/reward interface. (`neurogenesis/environments/`)
- [x] T005 Implement random policy and a simple tabular/linear or rate-network baseline. (`neurogenesis/learners/`)
- [x] T006 Add unit, integration, scientific-invariant and smoke tests. (`tests/`)
- [x] T007 Add CI for formatting, lint, type checks and tests. (`.github/workflows/ci.yml`)
- [x] T008 Demonstrate a repeatable smoke run and produce an artifact bundle. (`configs/experiments/smoke.yaml`, `neurogenesis/cli/main.py`, `neurogenesis/experiments/runner.py`)

## M1 — Minimal SNN

- [x] T010 Implement and test LIF cell dynamics with explicit units and time step. (`neurogenesis/learners/lif.py`, `tests/unit/test_lif_cell.py`)
- [x] T011 Implement a small network and readout with full state reset/serialization. (`neurogenesis/learners/snn.py`, `neurogenesis/config/schema.py`, `tests/unit/test_spiking_network.py`)
- [x] T012 Record spike, membrane, activity and weight diagnostics. (`neurogenesis/experiments/diagnostics.py`, `neurogenesis/experiments/runner.py`, `tests/integration/test_snn_diagnostics_bundle.py`)
- [x] T013 Compare to non-spiking baseline under matched conditions. (`experiments/cards/EXP-0001-m1-snn-baseline.yaml`, `experiments/run_exp0001.py`, `experiments/reports/EXP-0001-m1-baseline-comparison.md`)

## M2 — Plasticity

- [x] T020 Add fixed-weight control. (`neurogenesis/config/schema.py`, `neurogenesis/learners/snn.py`, `tests/unit/test_fixed_weight_control.py`)
- [x] T021 Implement pair-based STDP with equation and timing tests. (`neurogenesis/learners/plasticity.py`, `neurogenesis/config/schema.py`, `tests/unit/test_pair_stdp.py`)
- [x] T022 Implement optional reward-modulated STDP/eligibility trace as a separate strategy. (`neurogenesis/learners/plasticity.py`, `neurogenesis/config/schema.py`, `tests/unit/test_reward_modulated_stdp.py`)
- [x] T023 Add stability checks and a preregistered comparison experiment. (`neurogenesis/experiments/diagnostics.py`, `experiments/cards/EXP-0002-m2-plasticity-comparison.yaml`, `experiments/run_exp0002.py`, `experiments/reports/EXP-0002-m2-plasticity-comparison.md`, `tests/integration/test_stability_checks.py`, `tests/smoke/test_exp0002_card_and_repeatability.py`)

## M3 — Prediction and curiosity

- [x] T030 Implement next-state prediction head and held-out prediction evaluation. (`neurogenesis/learners/prediction.py`, `neurogenesis/config/schema.py`, `neurogenesis/experiments/runner.py`, `tests/unit/test_prediction_head.py`)
- [x] T031 Add random, reward-only and prediction-error exploration conditions. (`neurogenesis/learners/exploration.py`, `neurogenesis/config/schema.py`, `neurogenesis/experiments/runner.py`, `tests/unit/test_exploration_strategies.py`)
- [x] T032 Add learning-progress/uncertainty exploration only after its metric is specified. (`experiments/METRICS.md`, `neurogenesis/learners/exploration.py`, `neurogenesis/config/schema.py`, `tests/unit/test_learning_progress_exploration.py`)
- [x] T033 Add noise-seeking and reward-hacking diagnostics. (`neurogenesis/environments/gridworld.py`, `neurogenesis/config/schema.py`, `neurogenesis/experiments/runner.py`, `experiments/cards/EXP-0003-m3-prediction-curiosity.yaml`, `experiments/run_exp0003.py`, `experiments/reports/EXP-0003-m3-prediction-curiosity.md`, `tests/integration/test_noise_seeking_and_reward_hacking.py`, `tests/smoke/test_exp0003_card_and_repeatability.py`)

## M4 — Memory and continual learning

- [x] T040 Implement bounded episodic memory with versioned schema. (`neurogenesis/memory.py`, `neurogenesis/config/schema.py`, `neurogenesis/config/load.py`, `neurogenesis/experiments/runner.py`, `tests/unit/test_episodic_memory.py`)
- [x] T041 Implement replay sampler and deterministic replay tests. (`neurogenesis/memory.py`, `neurogenesis/config/schema.py`, `neurogenesis/learners/snn.py`, `neurogenesis/experiments/runner.py`, `tests/unit/test_replay_sampler.py`)
- [x] T042 Create multi-task sequence and forgetting/transfer metrics. (`experiments/METRICS.md`, `neurogenesis/experiments/continual.py`, `tests/integration/test_continual_learning.py`)
- [x] T043 Run replay ablation and report retention vs compute/memory cost. (`experiments/cards/EXP-0004-m4-replay-ablation.yaml`, `experiments/run_exp0004.py`, `experiments/reports/EXP-0004-m4-replay-ablation.md`, `tests/smoke/test_exp0004_card_and_repeatability.py`)

## M5 — Meta-plasticity and curriculum

- [x] T050 Implement bounded meta-parameter controller with frozen incumbent. (`neurogenesis/meta.py`, `neurogenesis/config/schema.py`, `neurogenesis/config/load.py`, `neurogenesis/experiments/runner.py`, `neurogenesis/experiments/continual.py`, `tests/unit/test_meta_controller.py`)
- [x] T051 Implement procedural task generator with training-only seeds. (`neurogenesis/curriculum.py`, `tests/unit/test_task_generator.py`)
- [x] T052 Validate task diversity/difficulty and prevent test leakage. (`experiments/METRICS.md`, `neurogenesis/curriculum.py`, `tests/unit/test_curriculum_diversity_and_leakage.py`)
- [x] T053 Evaluate cross-task and cross-environment transfer. (`experiments/cards/EXP-0005-m5-meta-transfer.yaml`, `experiments/run_exp0005.py`, `experiments/reports/EXP-0005-m5-meta-transfer.md`, `tests/smoke/test_exp0005_card_and_repeatability.py`)

## M6 — Neuroscience data pilot

- [x] T060 Select one exact dataset after question-first review. (`data/DATASET_SELECTION_M6.md`)
- [x] T061 Create complete dataset manifest and terms review. (`data/manifests/allen-cell-types-mouse-visp.yaml`, `data/manifests/allen-cell-types-mouse-visp-terms-review.md`, `research/SOURCES.yaml`)
- [x] T062 Implement data adapter and format validation. (`neurogenesis/data.py`, `tests/fixtures/allen_visp_synthetic_bundle.json`, `tests/unit/test_allen_data_adapter.py`)
- [x] T063 Run small reproducible analysis with modality-appropriate claims. (`experiments/cards/EXP-0006-m6-mouse-lif-calibration.yaml`, `experiments/run_exp0006.py`, `experiments/reports/EXP-0006-m6-mouse-lif-calibration.md`, `tests/smoke/test_exp0006_card_and_repeatability.py`)

## M7 — Controlled architecture evolution (optional)

- [x] T070 Define the allowed candidate mutation schema. (`neurogenesis/evolution.py`, `tests/unit/test_candidate_schema.py`)
- [x] T071 Implement isolated candidate execution and independent evaluation. (`neurogenesis/evolution.py`, `neurogenesis/evolution_worker.py`, `tests/integration/test_isolated_candidate_eval.py`)
- [x] T072 Add regression gates and manual promotion workflow. (`neurogenesis/evolution.py`, `experiments/cards/EXP-0007-m7-controlled-evolution.yaml`, `experiments/run_exp0007.py`, `experiments/reports/EXP-0007-m7-controlled-evolution.md`, `tests/integration/test_regression_and_promotion.py`, `tests/smoke/test_exp0007_m7_smoke.py`)

## Task rules

- Do not start M1 until M0 acceptance is satisfied.
- Do not begin external data acquisition before M6 task T060 is approved.
- Do not implement a dashboard before the CLI and experiment artifacts are stable.
- Do not enable autonomous source-code self-modification.
- Every completed task must update this file and include the exact commit/test evidence in the completion report.
