# NeuroGenesis

<p align="center">
  <strong>A research-first platform for brain-inspired continual learning</strong><br/>
  <em>Can an artificial learner become better at learning through experience?</em>
</p>

<p align="center">
  <img alt="Research specification" src="https://img.shields.io/badge/status-research%20specification-52677d?style=flat-square" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-385b78?style=flat-square&logo=python&logoColor=white" />
  <img alt="PyTorch planned" src="https://img.shields.io/badge/PyTorch-planned-bb796b?style=flat-square&logo=pytorch&logoColor=white" />
  <img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache--2.0-6f896c?style=flat-square" />
  <img alt="Research project" src="https://img.shields.io/badge/focus-continual%20learning-8d7954?style=flat-square" />
</p>

<p align="center">
  <img src="assets/neurogenesis-architecture.png" alt="Proposed NeuroGenesis system architecture" width="100%" />
</p>

> **Current status:** This repository contains the research specification, architecture, data-governance rules and staged implementation plan. The runnable research core has not yet been implemented. The first milestone is M0 in [TASKS.md](TASKS.md).

## Overview

NeuroGenesis investigates whether an artificial learner can acquire increasingly reusable capabilities through ongoing interaction. The project studies selected computational ideas inspired by neuroscience:

- Predictive internal models and error-driven learning.
- Recurrent and spiking neural dynamics.
- Local or semi-local synaptic plasticity.
- Episodic memory, replay and consolidation.
- Curiosity and learning-progress-driven exploration.
- Continual learning, transfer and controlled meta-plasticity.

The goal is not to copy every human neuron or claim to reproduce a human mind. It is to build small, reproducible learning systems and test whether specific brain-inspired mechanisms improve learning, retention and transfer under controlled conditions.

## The central research question

> **Can a resource-bounded artificial learner improve its ability to learn unfamiliar tasks through experience, retain useful previous capabilities, and adapt how it learns, without relying on an undisclosed pretrained language model or leaking evaluation data?**

The primary hypothesis (H1) is that combining predictive state representations, local plasticity with eligibility traces, experience replay and learning-progress-driven exploration may improve sequential learning and transfer compared with matched simpler baselines. H1 is a hypothesis and may be rejected.

## Research objectives

1. Build controlled environments with reproducible task sequences.
2. Establish random, tabular/linear, feed-forward and recurrent neural baselines.
3. Implement a small spiking neural network with documented dynamics and diagnostics.
4. Compare fixed weights, STDP and reward-modulated plasticity as separate conditions.
5. Test prediction, curiosity, memory replay and meta-plasticity through ablations.
6. Measure retention, forgetting, transfer, resource cost and failure modes.
7. Use selected neuroscience datasets only after a question-first data and licensing review.
8. Evaluate self-improvement proposals in isolation against frozen baselines.

## System architecture

The diagram shows the **proposed software architecture**, not a literal map of human brain regions. The environment, learner, memory, plasticity controller and evaluator are separate modules so each mechanism can be tested independently.

![NeuroGenesis system architecture](assets/neurogenesis-architecture.png)

## Experience-driven learning cycle

The learner observes an environment, predicts what may happen, acts, measures the resulting error and feedback, and updates selected state or parameters. Eligible experiences may later be replayed. A slower controller may adapt approved learning parameters after the basic mechanisms are validated.

![NeuroGenesis experience-driven learning cycle](assets/neurogenesis-learning-loop.png)

Prediction error is not automatically curiosity. Noisy or unpredictable inputs can produce large errors without being informative. The project therefore evaluates random exploration, reward-only, prediction-error, learning-progress and uncertainty/information-gain conditions separately.

## Neural mechanisms under study

The figure illustrates candidate computational abstractions: a simplified leaky integrate-and-fire (LIF) unit, a pair-based spike-timing-dependent plasticity (STDP) curve, and a three-factor learning abstraction.

![Simplified neural mechanisms under study](assets/neurogenesis-neural-mechanisms.svg)

These models are simplifications. STDP effects vary by cell type, brain region and experimental conditions. A simulated neuron is not a biological neuron, and a model matching one neural statistic is not a model of a human mind. See [SCIENTIFIC_SCOPE.md](SCIENTIFIC_SCOPE.md) and [architecture/LEARNING_RULES.md](architecture/LEARNING_RULES.md).

## Research hypotheses

| ID | Hypothesis to test | Required comparison |
|---|---|---|
| H1 | Combining brain-inspired mechanisms improves continual learning. | Matched non-plastic and single-mechanism baselines |
| H2 | Prediction error or information gain can improve exploration. | Random and reward-only exploration |
| H3 | Replay or consolidation can reduce forgetting. | No-memory and memory-without-replay controls |
| H4 | A slow meta-controller can adapt learning parameters. | Fixed parameters on held-out task sequences |
| H5 | Acquired skills can transfer compositionally. | New layouts, rule combinations and held-out task families |

Every hypothesis requires a preregistered experiment card. Negative results must be retained and reported.

## Implementation roadmap

The work is staged. Do not skip baseline and reproducibility work, and do not begin large neuroscience-data downloads before an exact dataset has been selected and approved.

![NeuroGenesis research roadmap](assets/neurogenesis-roadmap.svg)

| Milestone | Scope | Exit evidence |
|---|---|---|
| M0 | Reproducible simulation baseline | Deterministic environments, baseline agents, tests and artifact bundle |
| M1 | Minimal spiking neural network | Tested LIF dynamics, state serialization and diagnostics |
| M2 | Synaptic plasticity | Fixed-weight, STDP and reward-modulated comparisons |
| M3 | Prediction and curiosity | Held-out prediction and exploration ablations |
| M4 | Memory and continual learning | Replay, retention, transfer and forgetting experiments |
| M5 | Meta-plasticity and curriculum | Bounded controller and leakage-resistant task generation |
| M6 | Neuroscience data pilot | One justified dataset, manifest, terms review and modality-appropriate analysis |
| M7 | Controlled architecture evolution | Isolated candidates, regression gates and rollback |

The authoritative task list is [TASKS.md](TASKS.md). Agents must work on the first unblocked task only.

## Data and scientific resources

The project begins with synthetic procedural environments. Real neuroscience data is a later calibration or comparison stream, not a source of unrestricted access to human thoughts.

| Resource | Possible use | Access and interpretation |
|---|---|---|
| [Allen Brain Map](https://brain-map.org/) | Cell morphology, electrophysiology and neuronal models | Verify exact species, region, protocol, record and terms |
| [Human Connectome Project](https://www.humanconnectome.org/) | Human structural/functional connectivity and behaviour | Study-specific access and data-use terms may apply |
| [DANDI Archive](https://dandiarchive.org/) | Neural recordings, optical physiology and behaviour | Pin a published version and inspect species and license |
| [OpenNeuro](https://openneuro.org/) | Human MRI, fMRI, EEG, MEG and related studies | Inspect dataset-specific license, metadata and access requirements |
| [BICCN](https://biccn.org/) | Cell census and multimodal atlas resources | Follow links to the exact authoritative study and data host |
| [NWB](https://nwb.org/) / [PyNWB](https://pynwb.readthedocs.io/) | Neurophysiology data format and API | A format is not a dataset or license |
| [BIDS](https://bids-specification.readthedocs.io/) | Neuroimaging organization standard | A specification is not a dataset or license |

**Data rule:** Publicly reachable does not mean unrestricted. Record the exact accession, version, DOI, species, modality, license/data-use terms, retrieval date and checksums. Raw or restricted data must remain outside Git. See [data/DATASETS.md](data/DATASETS.md) and [data/DATA_GOVERNANCE.md](data/DATA_GOVERNANCE.md).

## Getting started

This repository is currently a research specification, not an installable application. Start by cloning the repository and reading its agent contract:

    git clone https://github.com/IamNishant51/neurogenesis.git
    cd neurogenesis

For AI coding agents:

1. Read [AGENTS.md](AGENTS.md) completely.
2. Read [PROJECT_CHARTER.md](PROJECT_CHARTER.md) and [SCIENTIFIC_SCOPE.md](SCIENTIFIC_SCOPE.md).
3. Read the architecture, implementation plan and experiment protocol.
4. Read dataset and safety rules before accessing data.
5. Start with T000 in [TASKS.md](TASKS.md).
6. Implement only the first unblocked task and report exact test evidence.

Agent-specific entry points: [Antigravity](agents/ANTIGRAVITY.md) · [OpenCode](agents/OPENCODE.md) · [Bootstrap prompt](agents/BOOTSTRAP_PROMPT.md).

## Repository map

| Path | Contents |
|---|---|
| AGENTS.md, GEMINI.md, agents/ | Mandatory instructions and agent workflows |
| PROJECT_CHARTER.md, SCIENTIFIC_SCOPE.md | Mission, hypotheses, terminology and non-claims |
| architecture/ | Architecture, learning rules and decision records |
| research/ | Literature review, sources registry and claims ledger |
| data/ | Dataset catalogue, manifests and data governance |
| experiments/ | Baselines, protocols, metrics and reproducibility |
| implementation/ | Technical stack, package layout and staged plan |
| operations/ | Security, safety and maintenance |
| TASKS.md | Ordered implementation backlog |
| assets/ | Source-controlled hand-drawn README diagrams |

## Scientific integrity

- Distinguish observations, derivations, hypotheses, assumptions and unknowns.
- Do not invent papers, DOIs, dataset IDs, licenses, metrics or experiment outcomes.
- Keep the learner separate from task generation and evaluation.
- Use matched compute/interaction budgets, independent seeds and ablations.
- Preserve negative results and report uncertainty and resource cost.
- Do not infer AGI, consciousness, sentience or human equivalence from benchmark scores or visualizations.

Read [research/RELATED_WORK.md](research/RELATED_WORK.md), [research/SOURCES.yaml](research/SOURCES.yaml) and [research/CLAIMS_LEDGER.yaml](research/CLAIMS_LEDGER.yaml) before making research claims.

## Contributing

Research and engineering contributions are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md), follow [AGENTS.md](AGENTS.md), and submit reproducible changes with tests, provenance and limitations. A successful software test is not, by itself, scientific evidence.

## License

NeuroGenesis is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for the full text and [LICENSE_POLICY.md](LICENSE_POLICY.md) for scope and third-party exclusions.

The repository license does **not** grant rights to external neuroscience datasets, third-party models, papers, trademarks or restricted human-subject data. Those materials remain subject to their own terms.
