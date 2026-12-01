# NeuroGenesis

**A research-first, brain-inspired continual-learning system.**

NeuroGenesis is an experimental research project investigating whether an artificial learner can acquire reusable capabilities through ongoing interaction, prediction, memory consolidation, plasticity, curiosity-driven exploration and controlled adaptation of its own learning mechanisms.

It is **not** a claim to have built AGI, consciousness, a human brain simulation or a digital human mind. The near-term objective is narrower and testable: build small, reproducible learners whose behaviour and learning dynamics can be compared against explicit baselines and carefully selected neuroscience observations.

> **Status:** documentation and research specification. No implementation should be assumed to exist until it is merged and tested.
>
> **Repository intent:** private research project by default. No license is granted by these documents. Dataset licenses and terms are independent of this repository.

## Start here (AI coding agents must follow this order)

1. Read [`AGENTS.md`](AGENTS.md) completely. It is the controlling project contract for OpenCode and Antigravity CLI.
2. Read [`PROJECT_CHARTER.md`](PROJECT_CHARTER.md) and [`SCIENTIFIC_SCOPE.md`](SCIENTIFIC_SCOPE.md).
3. Read [`architecture/ARCHITECTURE.md`](architecture/ARCHITECTURE.md), [`implementation/IMPLEMENTATION_PLAN.md`](implementation/IMPLEMENTATION_PLAN.md), and [`experiments/EXPERIMENT_PROTOCOL.md`](experiments/EXPERIMENT_PROTOCOL.md).
4. Read [`data/DATASETS.md`](data/DATASETS.md) and [`data/DATA_GOVERNANCE.md`](data/DATA_GOVERNANCE.md) before accessing any dataset.
5. Read [`research/RELATED_WORK.md`](research/RELATED_WORK.md) and [`research/SOURCES.yaml`](research/SOURCES.yaml) before making scientific claims or selecting methods.
6. Start with [`TASKS.md`](TASKS.md). Implement only the next unblocked milestone. Do not skip the baseline and reproducibility work.

## Project objective

Build a small artificial learning organism that can:

- observe a controlled environment;
- learn predictive representations of state transitions;
- select informative experiences rather than relying only on externally assigned tasks;
- update selected synaptic parameters or network state through explicit learning rules;
- consolidate and retrieve experience without silently leaking test information;
- transfer useful skills to new task instances;
- detect when environmental rules change;
- test controlled changes to its own learning strategy against frozen baselines.

The project begins with simple procedural environments. Neuroscience datasets are used to calibrate or compare selected mechanisms, not as a magical dump of human thoughts.

## Non-goals

- Reconstructing the complete human connectome or all human neuronal activity.
- Claiming that fMRI, EEG, cell atlases or a dataset contain a person's complete thoughts.
- Building a conversational assistant as the core research contribution.
- Using a pretrained LLM as the learner in the first controlled experiments.
- Unrestricted self-modifying code, autonomous access to the host machine, or unreviewed deployment.
- Claiming consciousness, sentience, human-level cognition, or AGI from benchmark scores.

## Research principles

1. **Evidence before claims.** Every scientific claim must be sourced or labelled as a hypothesis.
2. **Baselines before novelty claims.** A new mechanism must beat relevant simpler baselines under matched budgets.
3. **Separate simulation from biology.** A useful engineering analogy is not evidence of biological equivalence.
4. **Preserve provenance.** Every dataset, experiment, model configuration, random seed and metric must be recorded.
5. **No silent data ingestion.** Dataset terms, consent constraints, licenses and privacy status must be reviewed first.
6. **Safe adaptation.** Candidate changes are evaluated in isolated copies; the current champion is immutable during evaluation.
7. **Reproducibility over impressive demos.** Every reported improvement must be rerunnable.

## Repository map

- `AGENTS.md` — mandatory instructions for all coding agents.
- `GEMINI.md` — Antigravity entry point that points to the same source of truth.
- `PROJECT_CHARTER.md` — mission, objectives, scope and success conditions.
- `SCIENTIFIC_SCOPE.md` — terminology, limits and scientific epistemology.
- `architecture/` — target architecture and design decisions.
- `research/` — literature, source registry and claim ledger.
- `data/` — dataset catalogue, access paths and governance rules.
- `experiments/` — protocols, baselines, metrics and reproducibility.
- `implementation/` — staged implementation plan, stack and target package layout.
- `agents/` — agent-specific workflows and initial prompts.
- `operations/` — security, safety and maintenance.
- `TASKS.md` — ordered milestone backlog.

## Quick start for humans

This repository initially contains specifications, not a runnable model. Clone it, read the documents above, then ask an agent to execute the first milestone in `TASKS.md`. Do not ask the agent to implement the entire research programme in one enormous change. To create the GitHub repository from this extracted folder, see [`PUBLISH_TO_GITHUB.md`](PUBLISH_TO_GITHUB.md).

## Current first milestone

**M0: Reproducible simulation baseline.** Create a small grid-world task suite, a random-policy baseline, a simple non-spiking neural baseline and an initial spiking-neural-network baseline. The first result should establish reliable measurement, not claim human-like intelligence.

## Citation and source policy

The authoritative external references are listed in [`research/SOURCES.yaml`](research/SOURCES.yaml). Verify current documentation and version compatibility before installing dependencies or downloading data. Where a source URL changes, update the registry with the date checked and a short change note.
