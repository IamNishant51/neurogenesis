# NeuroGenesis Architecture

## 1. Architecture goals

The architecture must allow us to test specific learning mechanisms independently. The learner, environment, task generator, evaluator and experiment runner must be separate components with explicit interfaces. A single large agent class is not acceptable.

## 2. High-level components

```mermaid
flowchart TD
  ENV[Environment] --> OBS[Observation encoder]
  OBS --> CORE[Recurrent learner / neural substrate]
  CORE --> ACT[Action or prediction head]
  ACT --> ENV
  CORE --> WM[Predictive world model]
  WM --> PE[Prediction error / information gain]
  ENV --> REW[Reward and task feedback]
  PE --> MOT[Exploration and motivation controller]
  REW --> MOT
  MOT --> ACT
  CORE --> EP[Episode memory]
  EP --> RP[Replay and consolidation]
  RP --> CORE
  CORE --> META[Slow meta-plasticity controller]
  META --> PLAST[Plasticity parameters]
  PLAST --> CORE
  GEN[Curriculum generator] --> ENV
  EVAL[Independent evaluator] --> REPORT[Experiment artifacts]
  ENV --> EVAL
  CORE --> EVAL
```

The diagram is a proposed software design. It is not a claim that the human brain uses this exact modular layout.

## 3. Component contracts

### 3.1 Environment

Responsibilities:
- expose observations, legal actions, rewards/feedback and termination state through a documented interface;
- expose a deterministic seed where possible;
- expose an explicit task specification to the experiment runner, not hidden labels to the learner;
- support train/validation/test split IDs and held-out generators;
- optionally expose privileged state only to the evaluator.

The environment must not expose evaluator-only answers to the learner.

### 3.2 Observation encoder

Convert raw observations into a versioned numerical representation. The first release uses small structured vectors or low-resolution symbolic observations. Image, audio and neural-recording encoders are later extensions.

All normalization statistics must be fit on training data only and versioned. The encoder must document units, ranges, missing-value handling and temporal alignment.

### 3.3 Neural substrate

Initial candidates:
- recurrent rate-based network (simple baseline);
- recurrent LIF spiking network (primary biologically inspired candidate);
- optional adaptive-exponential or conductance-based model only when a specific experiment justifies the added complexity.

The first SNN implementation should be small, deterministic under a fixed seed as far as the backend permits, and instrumented to record spike counts, membrane statistics, weight norms and firing-rate distributions.

### 3.4 Plasticity subsystem

Implement learning rules as replaceable modules, not logic embedded in model forward passes. Candidate rules:
- fixed-weight/no-plasticity control;
- surrogate-gradient training baseline;
- pair-based STDP as a local timing-dependent baseline;
- reward-modulated STDP with eligibility traces as an experimental candidate;
- optional homeostatic scaling or intrinsic excitability adaptation as separate ablations.

Every rule must state its equations, update timing, units, parameter constraints, reset behaviour and biological simplifications. Do not claim a rule is biologically universal.

### 3.5 Predictive model

Predict a clearly defined target, initially next observation/state or selected state features. Measure prediction loss on held-out transitions. Keep prediction model and policy head separate where possible so prediction can be tested independently.

A prediction error is not automatically useful curiosity. High error can arise from noise. Curiosity must be evaluated against random exploration and preferably use progress/information gain, uncertainty calibration or controllable novelty.

### 3.6 Motivation/exploration controller

Initial baselines:
- random policy;
- extrinsic reward only;
- prediction-error bonus;
- learning-progress bonus;
- uncertainty/information-gain proxy.

Do not combine all bonuses immediately. Run ablations. Cap intrinsic rewards, log their scale and verify that the learner does not exploit noise or repeat trivial novelty.

### 3.7 Episodic memory and replay

Store bounded, versioned episodes or transitions with task ID, environment version, seed, observation/action/reward sequence, learner checkpoint reference and timestamp. Do not store private human subject information in general-purpose replay buffers.

Replay sampling must not leak test examples into training. Record buffer capacity, eviction, sampling policy and replay ratio. Evaluate both with and without replay.

### 3.8 Meta-plasticity controller

Only after fixed learning rules are stable, test a slower controller that can adjust a small approved set of meta-parameters, such as learning rate, eligibility decay, homeostatic target or replay ratio. Parameter search is bounded and logged. No unrestricted topology/code mutation is allowed in the initial version.

### 3.9 Curriculum/task generator

Generate procedural task variations with explicit difficulty and novelty metadata. The generator must not inspect hidden evaluator labels. It must be tested for degenerate curricula and learner-generator collusion.

Use a frozen held-out task generator for final evaluation. Training task-generation seeds must not overlap test seeds.

### 3.10 Independent evaluator

The evaluator is a separate package/process. It reads frozen result manifests and computes metrics. The learner cannot import or modify hidden test labels or scorer implementation. Evaluator changes require review and a new evaluation version.

### 3.11 Experiment runner

Owns configuration resolution, seeds, checkpointing, resource limits, run IDs, logs, metrics and artifact manifests. Every run must be restartable or clearly marked non-resumable.

## 4. Data flow

1. Runner creates an immutable experiment manifest.
2. Environment produces observation and legal-action metadata.
3. Encoder produces model input.
4. Learner updates recurrent state and emits action/prediction.
5. Environment returns next observation and feedback.
6. Plasticity module applies the configured update.
7. Memory stores eligible experiences.
8. Replay/consolidation is invoked on an explicit schedule.
9. Evaluator reads outputs after the run; it does not feed test labels to the learner.
10. Artifact store captures configuration, versions, logs, checkpoints and metrics.

## 5. State boundaries

Separate state into:
- **ephemeral runtime state:** membrane potentials, recurrent state, current episode;
- **learned parameters:** synaptic weights and model parameters;
- **episodic memory:** bounded raw/processed transitions;
- **consolidated memory:** compressed, versioned experience summaries or prototypes;
- **meta-parameters:** learning-rule/controller configuration;
- **experiment state:** run IDs, seeds, metrics and provenance.

Every state type must have explicit save/load schemas and version migrations.

## 6. Initial performance assumptions

The first target is a single workstation with a 6 GB GPU, with CPU fallback. No claim of human-brain-scale simulation is made. Start with a few hundred to a few thousand model units only if memory/performance measurements justify it. Exact network sizes are pilot parameters, not fixed scientific truths.

## 7. Extension points

Later additions may include neural-data adapters, visual streams, event cameras, audio, richer world models, multiple environment families and human behavioural comparisons. Each extension requires an ADR, data-use review and benchmark plan.
