# Related Work and Reading Map

The list is a starting point, not a claim that these papers are exhaustive or all directly comparable. Re-check versions and read methods/results before adopting a method. The machine-readable registry is `research/SOURCES.yaml`.

## 1. Online learning in spiking networks

### BrainTrace (Nature Communications, January 2026)

Paper: https://www.nature.com/articles/s41467-026-68453-w

The authors present a model-agnostic online-learning framework for spiking neural networks with linear memory scaling and a compiler for generating optimized online-learning code for specified neuron/synapse dynamics. The paper reports fitting a whole-brain-scale *Drosophila* SNN to region-level functional activity. The public implementation is at https://github.com/chaobrain/braintrace and its documentation is at https://brainx.chaobrain.com/braintrace/. The repository declares Apache-2.0; re-check the exact LICENSE and dependency terms before reuse. The docs describe a Python 3.11+ JAX-based installation path. This is not whole-human-brain emulation and does not establish human-like cognition. Treat it as a candidate to evaluate, not as a mandatory dependency.

## 1A. Synaptic plasticity and delayed reward assignment

### Bi & Poo (1998), spike-timing-dependent synaptic modifications

Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC6793365/
DOI: https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998

An experimental study of cultured rat hippocampal neurons showing that persistent synaptic potentiation/depression can depend on correlated pre- and postsynaptic spike timing, with dependencies on synaptic strength and postsynaptic cell type. Use it to motivate a controlled STDP candidate, not a universal rule.

### Izhikevich (2007), distal reward problem

Paper: https://pubmed.ncbi.nlm.nih.gov/17220510/
DOI: https://doi.org/10.1093/cercor/bhl152

A model network links STDP with a slower dopamine modulation to address delayed reward assignment. This motivates an eligibility-trace/three-factor candidate. It is a computational model, not a complete account of biological dopamine signalling.

## 2. World models and experience-based control

### DreamerV3

Paper: https://arxiv.org/abs/2301.04104

A model-based reinforcement-learning agent learns a predictive latent world model and improves behaviour using imagined trajectories. It is a useful reference for predictive representations and model-based control. It is not a biological brain model. Compare the paper's actual environment/task setup and resource budget before using its results as a baseline.

## 3. Open-ended learning and generated challenges

### POET

Paper: https://arxiv.org/abs/1901.01753

POET studies paired evolution of agents and environments. It motivates environment generation and transfer between task instances. Its original results should not be generalized to arbitrary cognition. Read the paper and code before implementing a reproduction.

## 4. Agent self-improvement (later research, not the core learner)

### Darwin Gödel Machine

Paper: https://arxiv.org/abs/2505.22954

Studies evolutionary improvement of coding agents through proposed code changes, benchmark evaluation and an archive. Useful for later research on bounded meta-improvement. It is not evidence that an agent can safely or generally redesign its own neural architecture.

## 5. Continual learning evaluation

### Continual Learning Bench (CL-Bench, 2026)

Paper: https://arxiv.org/abs/2606.05661

Project site and benchmark: https://continual-learning-bench.com/

Tests sequential experience-driven improvement of LLM agents in stateful task environments. It is relevant for benchmark design and the distinction between prior model capability and learning gain. It is not an SNN benchmark; use it as an evaluation-design reference, not as direct evidence of biological learning.

### Continual Learning Exam (2026)

Paper: https://arxiv.org/abs/2610.33956

An expert-authored sequential task benchmark for LLM agents. Relevant to long-horizon retention and task progression; it does not directly evaluate spiking neural networks.

## 6. Neuroscience tools and data standards

- Allen Brain Map / Cell Types Database: https://brain-map.org/ and https://brain-map.org/support/documentation/cell-types-database-api
- Human Connectome Project: https://www.humanconnectome.org/
- DANDI: https://dandiarchive.org/ and https://docs.dandiarchive.org/
- OpenNeuro: https://openneuro.org/ and https://docs.openneuro.org/
- BIDS: https://bids-specification.readthedocs.io/
- NWB / PyNWB: https://nwb.org/ and https://pynwb.readthedocs.io/
- BICCN: https://biccn.org/

## 7. Neuromorphic and SNN tools

- snnTorch: https://snntorch.readthedocs.io/
- Brian 2: https://brian2.readthedocs.io/
- NEST: https://nest-simulator.readthedocs.io/
- NEURON: https://www.neuronsimulator.org/
- Arbor: https://docs.arbor-sim.org/
- Nengo: https://www.nengo.ai/documentation/

## 8. Required literature-review workflow

For every method selected for implementation:

1. Read the paper, supplement and official code if available.
2. Record the exact version and publication status (preprint, conference, journal).
3. Extract the task, dataset, model, baselines, metrics, compute budget and limitations.
4. Reproduce a minimal result or document why reproduction is infeasible.
5. Add a method card under `research/method_cards/`.
6. Do not copy code or data until license and provenance are reviewed.


## Interpreting fMRI and BOLD data

Human Connectome Project and OpenNeuro datasets can provide valuable structural and functional measurements, but BOLD fMRI is a hemodynamic signal rather than a direct recording of action potentials. Logothetis et al. (2001) investigated the physiological basis of the fMRI signal in monkey visual cortex and compared BOLD responses with local field potentials and neuronal activity. This paper is a useful primary reference for avoiding the category error of treating an fMRI time series as a neuron-spike target. Its findings are specific to the study and should not be overgeneralized to every region, task, or imaging protocol. See the `logothetis-2001-bold` entry in `SOURCES.yaml`.
