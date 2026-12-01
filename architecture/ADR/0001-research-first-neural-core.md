# ADR-0001: Research-first neural core, no LLM in primary learner

- **Status:** Accepted as initial project policy
- **Date:** 2026-12-01

## Context

The project asks whether brain-inspired mechanisms can support continual learning. If a pretrained LLM supplies concepts, plans or hidden solutions during the primary experiment, observed performance cannot be attributed to the new learner. Large neural simulations and human datasets are also not suitable as the first engineering milestone.

## Decision

The first controlled learner will be a small, explicitly initialized neural system tested in synthetic/procedural environments. The first primary comparison will include non-spiking and spiking baselines. LLMs may assist software development and literature review but are not part of the learner's runtime path in the primary experiments.

## Consequences

- Initial capabilities will be narrow and non-linguistic.
- Results can be attributed more cleanly to the learning architecture.
- The project can run on modest hardware.
- Human-like general intelligence is not an early deliverable.
- Later LLM integration requires a separate experiment and explicit baseline.

## Reconsideration criteria

Revisit only after M0-M3 have reproducible results and a written experiment shows why an LLM component is necessary and how its prior knowledge will be controlled.
