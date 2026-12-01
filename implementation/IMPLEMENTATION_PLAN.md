# Implementation Plan

This is the ordered implementation plan. Agents must not skip milestones or implement future features simply because they appear in this document.

## M0 — Repository and experimental skeleton

**Goal:** establish the software foundation without claiming a learning result.

Deliverables:
- Python package skeleton and `uv` project configuration;
- typed experiment configuration schema;
- structured logging and run manifest;
- deterministic toy environment interface;
- random policy baseline;
- simple rate-based baseline;
- unit/integration test layout;
- smoke-run CLI;
- CI for format, lint, type checks and tests.

Acceptance:
- clean setup from documented instructions on Linux and Windows where dependencies allow;
- fixed-seed synthetic environment produces repeatable transition sequence;
- each run saves config, seed, commit and metrics manifest;
- no network or external dataset required for tests.

## M1 — First spiking learner

**Goal:** add a minimal, observable SNN baseline.

Deliverables:
- documented LIF model;
- recurrent or feed-forward architecture selected by experiment card;
- state reset and serialization;
- spike/membrane instrumentation;
- simple readout and action selection;
- synthetic spike tests.

Acceptance:
- neuron dynamics match hand-calculated small test cases within tolerance;
- state reset is verified;
- firing-rate stability tests detect silent/exploding regimes;
- no claim of biological equivalence.

## M2 — Plasticity mechanisms

**Goal:** compare explicit learning rules.

Deliverables:
- fixed-weight control;
- pair-based STDP baseline;
- optional reward-modulated STDP with eligibility trace;
- equations and parameter units in docs;
- tests for update sign, timing, bounds and reset behavior;
- learning/retention evaluation.

Acceptance:
- synthetic timing tests verify expected update direction under defined assumptions;
- update magnitudes are bounded or divergence is detected;
- each learning rule can be enabled/disabled independently;
- baseline comparisons are complete.

## M3 — Predictive world model

**Goal:** learn to predict next state/observation and use prediction error as a measured signal.

Deliverables:
- next-state prediction head;
- held-out transition loss;
- prediction-error logs;
- baseline against a model without prediction.

Acceptance:
- predictions are evaluated on unseen transitions;
- training/test leakage tests pass;
- predictive accuracy does not get confused with task reward.

## M4 — Curiosity and exploration

**Goal:** test informative exploration.

Deliverables:
- random, reward-only and prediction-error/learning-progress policies;
- intrinsic/extrinsic reward logging;
- noise-seeking and reward-hacking diagnostics.

Acceptance:
- curiosity is compared to random exploration under matched budgets;
- held-out learning progress, not raw training error, is used where appropriate;
- the system cannot access hidden task labels.

## M5 — Episodic memory and replay

**Goal:** test whether replay improves retention/transfer.

Deliverables:
- bounded episode store;
- replay sampler;
- serialization and schema version;
- no-replay and matched-capacity controls.

Acceptance:
- retention and forgetting are measured across task sequences;
- test data never enters replay;
- replay sampling can be deterministically reproduced.

## M6 — Adaptive learning strategy

**Goal:** bounded meta-plasticity.

Deliverables:
- slow controller for a small whitelist of hyperparameters;
- candidate vs incumbent evaluation;
- frozen evaluator;
- regression guard and human approval gate.

Acceptance:
- controller improves against fixed hyperparameter baselines on held-out task sequences;
- no access to test labels or scorer code;
- candidate rollback is tested.

## M7 — Neuroscience data pilot

**Goal:** validate a narrow mechanism against a carefully chosen public recording dataset.

Deliverables:
- dataset manifest and terms review;
- parser/adapter for one selected dataset;
- preprocessing with units and provenance;
- train/validation/test split at the correct subject/session level;
- explicit modality-appropriate evaluation.

Acceptance:
- exact data version and checksums recorded;
- privacy and license requirements met;
- a reviewer can reproduce a small subset analysis;
- no claim beyond the data's modality.

## M8 — Transfer and open-ended curriculum

**Goal:** investigate whether task generation creates progressive learning rather than easy-task loops.

Deliverables:
- procedural task generator;
- novelty/difficulty metrics;
- frozen held-out generator;
- teacher-student collusion diagnostics;
- cross-environment transfer experiments.

Acceptance:
- generated curriculum difficulty and diversity are measured;
- held-out task performance improves, not only training curriculum score;
- generator and learner cannot tamper with evaluation.

## M9 — Controlled architecture evolution (optional research)

**Goal:** test candidate changes to selected architecture/configuration.

Allowed initial mutations: bounded changes to a documented whitelist of non-safety parameters or small topology choices in a candidate workspace. No arbitrary source-code rewriting.

Acceptance:
- immutable incumbent;
- sandboxed candidate;
- independent evaluator;
- repeatable multi-seed evidence;
- manual promotion approval;
- rollback path.

## Exit criteria

Milestones can be marked complete only with tests, artifact bundles, source provenance and a short report stating what was and was not demonstrated. The roadmap is not a promise that every stage will succeed.
