# Neuroscience Primer for Implementers

This is an engineering primer, not a substitute for neuroscience training. Use the cited primary literature and dataset documentation before translating a biological statement into code.

## 1. Neurons and spikes

Biological neurons integrate synaptic and intrinsic currents. When membrane voltage and conductances evolve under a cell's dynamics, the cell may emit an action potential. Artificial spiking neurons approximate selected dynamics.

A leaky integrate-and-fire (LIF) model is a useful first abstraction: membrane potential integrates input and decays toward a resting value; crossing a threshold emits a spike and triggers a reset. It omits many biological details such as dendritic computation, ion-channel diversity and complex adaptation.

## 2. Synapses and plasticity

Synapses transmit and transform signals between neurons. Their efficacy can change. The project may test:

- **Hebbian-like plasticity:** correlated activity can change connection strength under a defined rule.
- **STDP:** changes depend on relative timing of presynaptic and postsynaptic activity; the sign and form are context-dependent.
- **Eligibility traces:** a temporary local record can bridge a delay between activity and a later teaching/modulatory signal.
- **Three-factor rules:** pre/post activity plus a third modulatory/teaching factor can update a synapse.
- **Homeostasis:** slower mechanisms can regulate activity or excitability to prevent runaway dynamics.
- **Metaplasticity:** prior activity or state can alter future plasticity thresholds or rates.

Implementation requirement: express each candidate update equation in its own document and test it on a minimal synthetic case before integrating it into the full learner.

## 3. Memory systems

Memory is distributed and multi-timescale. For engineering experiments, use a deliberately simplified decomposition:

- working/active state: information needed for the current sequence;
- episodic memory: a record of particular experiences;
- semantic/procedural consolidation: reusable information distilled from repeated experience;
- replay: reactivation or sampling of past experiences for learning or retention.

Do not describe a single replay buffer as a hippocampus. It is an engineering mechanism inspired by one family of memory findings.

## 4. Prediction and predictive processing

A predictive learner estimates future observations or latent state. Prediction errors can supply a learning signal and may help direct attention. This project treats predictive processing as a family of testable computational ideas, not a universal settled theory of cognition.

## 5. Neuromodulation and motivation

Biological neuromodulators influence learning, motivation and circuit dynamics in context-dependent ways. A scalar reward/novelty signal in NeuroGenesis is an abstraction. Keep each signal named by its implemented computational meaning, for example `extrinsic_reward`, `prediction_error`, `learning_progress` or `uncertainty_estimate`. Do not label a generic variable `dopamine` unless it models a specific, sourced biological mechanism.

## 6. Timescales

Fast neural dynamics, synaptic updates, replay/consolidation and long-term adaptation occur on different timescales. The software should represent these as separate update schedules. Avoid hard-coding universal human timescales into a toy simulator.

## 7. Required questions before implementing a biological analogy

1. What specific finding or model motivates this mechanism?
2. Which species, brain region, cell type, task and measurement support it?
3. What exact state variable or equation is represented?
4. What relevant biology is omitted?
5. What baseline could test whether the mechanism helps?
6. What ablation could falsify the proposed benefit?
7. What observation would count against the hypothesis?
