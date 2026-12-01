# Experiment Protocol

## 1. Purpose

This protocol prevents accidental self-deception. A run is not evidence unless it has an immutable configuration, predefined metrics, baselines, isolated evaluation and recorded artifacts.

## 2. Required experiment card

Every scientific run must have a card in `experiments/cards/` before the run begins:

```yaml
id: EXP-0001
status: proposed  # proposed | approved | running | complete | rejected
question: ""
hypothesis: ""
mechanism_under_test: []
independent_variables: []
controlled_variables: []
training_environment: ""
validation_environment: ""
test_environment: ""
baselines: []
primary_metrics: []
secondary_metrics: []
compute_budget: ""
seeds: []
run_count: 0
exclusion_rules: []
analysis_plan: ""
expected_failure_modes: []
source_ids: []
owner_approval: "pending"
```

Do not edit the hypothesis or primary metric after viewing test results. Any change creates a new experiment version and must be disclosed as exploratory.

## 3. Split isolation

- Generate training, validation and test task seeds from separate recorded seed namespaces.
- The learner may see training observations and training feedback only.
- Validation can be used for model selection only if the experiment card allows it.
- Test environments, hidden labels and evaluator code are not imported into the learner process.
- Curriculum generator code may not read test task solutions.
- Log any accidental test exposure and invalidate the affected run.

## 4. Matched budgets

Compare methods under matched or explicitly normalized:
- environment interactions;
- wall-clock time;
- total optimization updates;
- parameter count/capacity where relevant;
- memory capacity;
- evaluation trials;
- hyperparameter search budget.

When budgets cannot be matched, report the difference and avoid attributing all gains to the method.

## 5. Randomness

Record seeds for Python, NumPy, PyTorch CPU/CUDA, environment, data sampler, simulator and task generator. Record hardware, OS, driver, CUDA runtime, package versions and nondeterministic operators. Run multiple seeds; choose their number from pilot variance and compute budget, not a convenient arbitrary count.

## 6. Logging

Each run records:
- experiment ID and run UUID;
- Git commit SHA and dirty-tree state;
- config hash and resolved config;
- package lock hash;
- hardware/runtime metadata;
- seed values;
- per-episode/task return and completion;
- prediction loss and calibration metrics;
- plasticity/update statistics;
- replay-buffer statistics;
- action/state distribution summaries;
- checkpoint paths and checksums;
- failures, interruptions and exclusions.

## 7. Analysis

Report mean and dispersion/uncertainty across seeds. Use confidence intervals or an appropriate statistical method. Preserve per-seed outcomes. Avoid selecting only the best seed. Use paired comparisons when task seeds can be shared fairly. Include effect sizes and computational cost.

## 8. Failure handling

A run that crashes, diverges, saturates or violates a protocol is not silently deleted. Store a failure status and enough logs to diagnose it. If a run is excluded, cite a preregistered exclusion rule or label the exclusion exploratory.

## 9. Result publication

A results report must include:
- research question and hypothesis;
- method and exact configuration;
- task/environment and split details;
- baselines and budgets;
- metrics and uncertainty;
- ablations;
- negative results;
- source and data provenance;
- limitations and non-claims;
- reproduction command.
