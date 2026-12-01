# Evaluation Metrics

No single metric defines intelligence. Report a vector of task, learning, retention, transfer and resource metrics.

## Task performance

- episodic return or task score;
- task completion rate;
- number of interactions to reach a predefined success threshold;
- time/compute to target performance.

## Continual learning

- average performance across task sequence;
- backward transfer / forgetting, with the exact convention defined in code;
- forward transfer to tasks not yet trained;
- retention after a delay or intervening task sequence;
- area under the learning curve;
- sample efficiency.

## Prediction/world model

- next-state prediction loss on held-out transitions;
- calibration/error by task and state region;
- error under distribution shift;
- uncertainty calibration if probabilistic predictions are used.

## Plasticity and neural dynamics

- firing-rate distribution;
- spike count and sparsity;
- membrane-potential statistics;
- weight norms and weight distribution;
- update magnitude and update frequency;
- stability indicators (exploding activity, silent units, saturation);
- energy/compute proxy where measured.

These are descriptive metrics, not proof of biological similarity. If comparing against biological data, specify exact recording modality, species, task and preprocessing.

## Exploration

- unique states/tasks visited;
- coverage of environment state space;
- learning progress (defined as change in held-out predictive/task error across windows);
- reward and intrinsic-reward decomposition;
- repeated/noisy-state exploitation diagnostics.

## Transfer and composition

- performance on held-out combinations of familiar factors;
- performance on new layouts/rule combinations;
- zero-shot vs few-shot adaptation curves;
- skill reuse ablation.

## Resource metrics

- wall-clock time;
- peak CPU and GPU memory;
- model parameter count;
- replay memory size;
- interactions and optimization steps;
- storage consumed.

## Reporting rules

- Keep per-seed raw metrics.
- Report uncertainty and effect sizes.
- Include all registered conditions or explain deviations.
- Do not present the best run as the typical result.
- Avoid composite “intelligence scores” until the metric is validated and preregistered.
