# Candidate Learning Rules and Mathematical Contracts

This document defines initial computational candidates. Equations are engineering specifications to test, not claims that they fully capture biological learning. Every implementation must add unit tests and expose parameters in config.

## 1. Leaky integrate-and-fire (LIF) baseline

A common current-based continuous-time form is:

\[
\tau_m \frac{dV_i(t)}{dt} = -(V_i(t)-V_{rest}) + R_m I_i(t)
\]

When \(V_i(t) \ge V_{th}\), emit a spike and reset to \(V_{reset}\), optionally applying a documented refractory period. A discrete numerical implementation must define the integration scheme and \(\Delta t\). Record units for voltage, current, resistance, time constant and threshold. Do not mix dimensionless and physical-unit parameters silently.

Initial tests:
- no-input decay approaches resting potential;
- constant input approaches the expected steady state;
- threshold crossing emits exactly one spike per refractory cycle;
- reset/refractory behaviour is correct;
- integration is stable at configured time step.

## 2. Pair-based STDP candidate

Define \(\Delta t = t_{post}-t_{pre}\). One illustrative additive pair rule is:

\[
\Delta w = \begin{cases}
+A_+ e^{-\Delta t/\tau_+}, & \Delta t > 0 \\
-A_- e^{\Delta t/\tau_-}, & \Delta t < 0
\end{cases}
\]

This is a conventional illustrative timing window, not a universal biological law. Multiple-pair accumulation, trace-based approximations, weight dependence, bounds and update ordering must be specified. A baseline implementation may clip weights to \([w_{min},w_{max}]\), but clipping can change dynamics and must be documented.

Tests must verify the sign of updates for controlled spike pairs, zero/near-zero time difference handling, bounded weights, deterministic trace updates and reset behaviour.

## 3. Reward-modulated eligibility-trace candidate

An eligibility trace \(e_{ij}\) may accumulate a local activity-dependent term and decay:

\[
\frac{de_{ij}}{dt}=-\frac{e_{ij}}{\tau_e}+g(\text{pre}_i,\text{post}_j)
\]

A delayed modulatory signal \(m_t\) can update a weight:

\[
\Delta w_{ij}=\eta\,m_t\,e_{ij}(t)
\]

Here \(m_t\) is a computational signal such as reward prediction error or another explicitly defined teaching signal. Do not automatically call it dopamine. Define how it is computed, normalized, delayed, clipped and logged. This rule is a candidate to compare against local STDP and non-plastic baselines.

## 4. Homeostatic candidate

A simple homeostatic controller may adjust a bias, threshold or multiplicative scale toward a target activity statistic. The target, averaging window, update rate and clipping bounds must be explicit. Do not add homeostasis to the first SNN before the no-homeostasis baseline is instrumented.

## 5. Predictive model

Let \(z_t\) be the learner representation, \(a_t\) an action and \(x_{t+1}\) a target observation. A deterministic predictor may minimize:

\[
\mathcal{L}_{pred}=\mathbb{E}[\|x_{t+1}-f_\theta(z_t,a_t)\|^2]
\]

A probabilistic model should use a specified negative log-likelihood and report calibration, not only mean error. Train/validation/test transitions must be separated by task seed or another defensible grouping to prevent near-duplicate leakage.

## 6. Learning-progress curiosity candidate

Raw prediction error can reward stochastic noise. A safer candidate is measured improvement in held-out prediction error over two non-overlapping windows:

\[
LP_t=\max(0,\operatorname{EMA}(L_{old})-\operatorname{EMA}(L_{new}))
\]

The implementation must define window lengths, EMA parameters, held-out sampling and update timing. Intrinsic reward may be capped:

\[
r^{int}_t=\min(r_{max},\beta LP_t)
\]

Run random-exploration, reward-only and prediction-error controls. Report intrinsic and extrinsic rewards separately. Add tests for reward hacking and noisy-state attraction.

## 7. Replay objective

Replay may sample stored transitions or episodes and apply a defined learner objective. Specify whether replay is uniform, prioritized or task-balanced; specify capacity and eviction. The evaluator must ensure no test transition appears in the replay buffer.

## 8. Meta-plasticity

The first meta-controller may select only a small whitelist of bounded parameters, such as \(\eta\), \(\tau_e\), replay ratio or a homeostatic rate. Candidate settings are evaluated on validation sequences; final test sequences remain hidden. Meta-controller updates must be logged and compared with fixed hyperparameter baselines.

## 9. Numerical and scientific caution

- Use explicit units or dimensionless normalization; never mix silently.
- Record integration method and time step.
- Test stability as parameters vary.
- Avoid claiming biological fidelity from the use of an LIF equation alone.
- Add a primary source for each biological interpretation in `research/SOURCES.yaml` before writing it as fact.
