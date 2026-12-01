# Required Baselines

Do not claim a mechanism works until it is compared against relevant simpler systems.

## Initial baselines

1. **Random policy:** establishes task difficulty and reward floor.
2. **Hand-coded reference policy:** where a simple valid policy exists, documents achievable task performance without learning.
3. **Linear/rate model:** small non-spiking model with comparable observations and readout.
4. **Recurrent rate network:** controls for recurrence without explicit spikes.
5. **SNN without plasticity:** same spiking dynamics, fixed weights after initialization or trained only in a clearly described initial phase.
6. **SNN with surrogate-gradient training:** conventional trainable SNN baseline.
7. **SNN with candidate local plasticity:** STDP or reward-modulated rule, tested as a distinct condition.
8. **SNN plus replay:** adds replay to the best relevant base learner.
9. **SNN plus intrinsic motivation:** adds one exploration signal at a time.

Not every baseline is required for every experiment. The experiment card must explain which baselines isolate the hypothesis.

## Required ablations

- no prediction model;
- prediction model but no curiosity bonus;
- random exploration instead of curiosity;
- no replay;
- no plasticity or fixed plasticity parameters;
- no meta-controller;
- shuffled or delayed reward/modulatory signal where scientifically appropriate;
- matched memory capacity without replay when comparing memory mechanisms.

## Baseline fairness

Keep observations, action spaces, training interactions, evaluation tasks and compute budgets as comparable as practical. Report mismatches. Tune baselines using the same validation budget. Do not tune one method extensively and leave another at arbitrary defaults.
