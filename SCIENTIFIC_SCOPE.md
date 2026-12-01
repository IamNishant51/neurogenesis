# Scientific Scope, Definitions and Non-Claims

## 1. What “human-like learning” means in this project

The phrase is too broad to serve as a metric. NeuroGenesis decomposes it into observable computational properties:

- **Online adaptation:** parameters, state or policies change as new experience arrives.
- **Continual learning:** performance can improve over a sequence of tasks while retaining useful earlier capabilities.
- **Prediction:** the learner predicts future observations or state transitions and uses errors to update its internal model.
- **Memory:** information from past episodes can affect future decisions after an intervening delay or task switch.
- **Replay/consolidation:** stored experiences are revisited or compressed to improve future learning or retention.
- **Intrinsic exploration:** the learner selects actions partly because they are informative or improve its model, not solely because an external reward says so.
- **Transfer:** previously acquired representations or procedures help with a distinct task or environment distribution.
- **Meta-learning/metaplasticity:** the system adapts aspects of its own learning process, such as plasticity rates or exploration policy.

These are functional properties. They do not prove that the system has human subjective experience, emotions, consciousness or a human-like mind.

## 2. Brain data are not equivalent to thoughts

Different measurement modalities answer different questions:

| Modality | Typical observable | What it does not directly provide |
|---|---|---|
| fMRI/BOLD | Slow, spatially distributed hemodynamic changes associated with neural activity | Individual action potentials or a literal transcript of thoughts |
| EEG | Scalp electrical potential differences with high temporal resolution and limited spatial localization | Precise single-neuron identity or complete brain state |
| MEG | Magnetic fields associated with neural activity | Complete cellular connectome |
| Intracranial electrophysiology | Local electrical activity from implanted electrodes | Whole-brain coverage; access is clinically/experimentally constrained |
| Calcium imaging | Indirect optical proxy of activity in labelled cells | Direct electrical spikes without assumptions and calibration |
| Extracellular spikes | Action potentials from detectable neurons near electrodes | Complete activity of all neurons in a brain |
| Cell atlas/transcriptomics | Cell types, gene expression and spatial/morphological information | A dynamic account of cognition or learning by itself |
| Connectomics | Structural connectivity at a given resolution | Functional state, synaptic efficacy at all times or full cognition |

Agents must state the modality, species, task, temporal/spatial resolution and sampling limitations when discussing any dataset.

## 3. Biological mechanisms are not settled one-to-one engineering recipes

- LIF and other spiking neuron models are simplifications of biological neurons.
- STDP is an observed family of timing-dependent plasticity effects; rules vary by cell type, brain region, state and protocol.
- Reward-modulated three-factor learning is a useful computational model, not a universal explanation of all learning.
- Hippocampal replay and systems consolidation are active research topics with multiple mechanisms and boundary conditions.
- Predictive processing/free-energy formulations are influential frameworks, not an uncontested complete theory of brain function.
- Neuromodulators have diverse circuit- and receptor-specific effects. A single scalar “dopamine” variable in a simulation is an abstraction.

Every implementation must document which biological details are represented, approximated or omitted.

## 4. No whole-brain emulation claim

The project does not have a complete human connectome, complete synaptic parameters, a complete history of neural activity, or a validated mapping from neural measurements to internal experience. A model trained on public brain data is not a copy of a participant's mind.

## 5. No AGI or consciousness claim

Do not infer AGI, consciousness, sentience, self-awareness or human equivalence from task performance, language output, neural activity visualization, or self-modifying code. Those terms require separate operational definitions and evidence outside the initial project scope.

## 6. Scientific labels

Use these labels in reports and code comments where epistemic status matters:

- `OBSERVED`: directly present in a source, recording or measured output.
- `DERIVED`: reproducible inference from explicit observations or calculations.
- `HYPOTHESIS`: a proposed explanation or future test.
- `ASSUMPTION`: a temporary engineering choice not yet empirically justified.
- `UNKNOWN`: insufficient evidence is currently available.
- `NOT_TESTED`: the question has not been evaluated.

Never label an implementation choice as a biological fact.
