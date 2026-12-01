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
- learning progress (defined below across non-overlapping windows);
- reward and intrinsic-reward decomposition;
- repeated/noisy-state exploitation diagnostics.

### Learning-progress (`LP_t`) metric specification

Let $L_t = \frac{1}{D}\|x_{t+1} - f_\theta(z_t, a_t)\|^2$ denote the **pre-update next-state prediction MSE** recorded at step $t$ before updating $f_\theta$ (units: dimensionless squared normalized observation error, $[\text{obs}^2]$). Fix window length $W \ge 2$ steps (default $W = 10$) and smoothing rate $\alpha \in (0, 1]$ (default $\alpha = 0.2$). For any window $(u_1, \dots, u_W)$, define its exponential moving average by $m_1 = u_1$ and $m_k = \alpha u_k + (1 - \alpha) m_{k-1}$ for $k = 2, \dots, W$, returning $\operatorname{EMA}_\alpha(u) = m_W$ (units: $[\text{obs}^2]$).

Over the two latest **non-overlapping** contiguous windows $\mathcal{W}_{\text{old}}(t) = (L_{t-2W+1}, \dots, L_{t-W})$ and $\mathcal{W}_{\text{new}}(t) = (L_{t-W+1}, \dots, L_t)$:

$$LP_t = \begin{cases} 0.0, & t < 2W, \\ \max\!\big(0.0,\; \operatorname{EMA}_\alpha(\mathcal{W}_{\text{old}}(t)) - \operatorname{EMA}_\alpha(\mathcal{W}_{\text{new}}(t))\big), & t \ge 2W, \end{cases}$$

with units of MSE reduction ($\Delta[\text{obs}^2]$ across $W$ steps). The corresponding capped intrinsic reward is $r^{\text{int}}_t = \min(r_{\max}, \beta \cdot LP_t)$ (units: dimensionless scalar reward, capped at $r_{\max}$), logged separately from environment reward $r^{\text{ext}}_t$. Under stationary unlearnable noise, $L_t$ fluctuates around a constant variance $\sigma^2$, so expected improvement vanishes ($LP_t \to 0$) even when raw prediction error $L_t$ stays large. For offline evaluation across checkpointed phases $k-1 \to k$, report held-out learning progress $\Delta \operatorname{MSE}^{\text{heldout}}_k = \max(0, \operatorname{MSE}^{\text{heldout}}_{k-1} - \operatorname{MSE}^{\text{heldout}}_k)$ strictly on seed-isolated `val`/`test` transitions.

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
