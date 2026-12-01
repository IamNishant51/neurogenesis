# Project Charter

## Working name

**NeuroGenesis** — an experimental brain-inspired continual-learning architecture.

## Mission

Investigate whether an artificial learner can acquire increasingly reusable capabilities through ongoing interaction by combining selected computational ideas inspired by neuroscience: predictive internal models, recurrent neural dynamics, synaptic plasticity, memory replay/consolidation, intrinsic motivation and slow adaptation of learning rules.

The mission is scientific, not promotional. A result that disproves the central hypothesis is a valid research outcome.

## Central research question

Can a resource-bounded artificial learner, starting from a controlled and explicitly documented initialization, improve its ability to learn unfamiliar tasks through experience while retaining prior capabilities, and can that improvement be attributed to specific brain-inspired mechanisms rather than to data leakage, extra compute or an LLM acting as an undisclosed teacher?

## Primary hypothesis (H1)

A learner combining (a) predictive state representations, (b) local or semi-local plasticity with eligibility traces, (c) experience replay/consolidation and (d) learning-progress-driven exploration will achieve better sequential learning and transfer than matched non-plastic and single-mechanism baselines on a defined suite of procedural environments.

H1 is a hypothesis, not an established fact. It may be rejected.

## Secondary hypotheses

- H2: An explicit prediction-error or information-gain signal can improve exploration over random exploration in selected environments.
- H3: Replay or consolidation can reduce forgetting relative to a no-replay learner under matched capacity and compute.
- H4: A slow meta-controller can adapt selected plasticity parameters better than fixed hyperparameters on a held-out distribution of task sequences.
- H5: Skills or representations learned in one environment family can transfer compositionally to a distinct but related family.

Every secondary hypothesis requires a preregistered experiment card before result inspection.

## Users and operating mode

The immediate operators are AI coding agents and the human project owner. Agents may research, implement and run approved experiments. They do not have authority to alter dataset agreements, access protected human data, remove safety gates, change the evaluation set, or promote self-modifying candidates without approval.

## Scope of the first research programme

1. Reproducible toy environments with observable state and deterministic transition options.
2. Small recurrent neural and spiking-neural learners.
3. Learning rules that can be measured and ablated.
4. Predictive learning and curiosity signals.
5. Episodic storage and replay.
6. Continual-learning, transfer and forgetting evaluations.
7. Small, documented neuroscience data pilots where licensing and suitability are established.

## Out of scope for initial release

- Whole-human-brain emulation.
- Consciousness or subjective experience claims.
- Human-level language or multimodal assistant behaviour.
- Unsupervised ingestion of arbitrary internet data.
- Autonomous scientific publication or claims of first-ever discovery.
- Model self-rewriting in production.
- Clinical, diagnostic, therapeutic or human-subject experimentation.

## Success criteria for the first credible research result

A result is credible only if:

1. The experiment is preregistered in an experiment card.
2. The environment generation and split protocol are reproducible.
3. The candidate and baselines receive comparable budgets.
4. The reported improvement is computed by evaluation code, not authored manually.
5. Multiple random seeds are run; uncertainty is reported.
6. Ablations isolate the contribution of the new mechanism.
7. A held-out task family or distribution is used for transfer claims.
8. The code, configuration, seeds, dependency lock and result artifacts are archived.
9. A separate evaluator validates score computation and split isolation.
10. Limitations and negative results are reported.

Numeric thresholds must be selected after a pilot estimates variance and cost. Do not invent a threshold before measuring baseline variance.

## Design principles

- Minimal first, biologically informed second, scale only after evidence.
- Use a language model as an optional research tool, not an invisible source of the learner's capability.
- Make the evaluator independent of the learner.
- Treat brain data as modality-specific observations with distinct measurement limits.
- Use biological inspiration as falsifiable constraints, not metaphor.
- Keep every learning mechanism independently switchable.

## Project ownership and decision authority

Repository owner: `IamNishant51` (as observed from the connected GitHub account). The human owner approves changes to scope, data-use agreements, privacy policy, public release, license, and candidate-promotion policy. AI agents may propose but not silently authorize those changes.
