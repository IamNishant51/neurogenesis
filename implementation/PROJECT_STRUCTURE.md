# Target Source-Code Layout

This is the proposed target layout, not a claim that the directories already exist. Implement incrementally, only when their milestone is active.

```text
neurogenesis/
  __init__.py
  config/
    schema.py
    load.py
  core/
    state.py
    interfaces.py
    organism.py
  neural/
    rate/
    spiking/
      lif.py
      population.py
      readout.py
      instrumentation.py
  plasticity/
    base.py
    stdp.py
    reward_modulated_stdp.py
    homeostasis.py
    metaplasticity.py
  world_model/
    predictor.py
    losses.py
    uncertainty.py
  motivation/
    exploration.py
    learning_progress.py
  memory/
    episode.py
    buffer.py
    replay.py
    consolidation.py
  environments/
    base.py
    gridworld/
    procedural/
  curriculum/
    generator.py
    difficulty.py
    novelty.py
  data/
    manifests.py
    nwb_adapter.py
    bids_adapter.py
    validation.py
  experiments/
    runner.py
    seeds.py
    artifacts.py
  evaluation/
    metrics.py
    scorer.py
    splits.py
  safety/
    sandbox.py
    candidate_gate.py
  cli/
    main.py

configs/
  environments/
  learners/
  experiments/

 tests/
  unit/
  integration/
  scientific_invariants/
  leakage/
  smoke/

scripts/
  validate_data_manifest.py
  run_smoke.py
  summarize_runs.py
```

## Module dependency direction

- `core` defines minimal interfaces and state schemas.
- `neural`, `plasticity`, `world_model`, `motivation`, `memory` depend on core interfaces, not on CLI or dashboard code.
- `environments` do not import learner internals.
- `evaluation` must not be imported by learner runtime except for public metric schemas; hidden scoring logic remains isolated.
- `experiments` orchestrates all modules.
- `data` imports external readers behind adapters.
- `safety` wraps candidate execution; candidate code must not import host secrets.
- `cli` is a thin entry point.

Avoid circular imports. Keep all public interfaces typed and versioned. A module is not required until an implementation milestone needs it.
