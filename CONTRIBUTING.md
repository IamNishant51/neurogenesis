# Contributing

## Before contributing

Read `AGENTS.md`, `SCIENTIFIC_SCOPE.md`, the relevant architecture document and the experiment protocol. Contributions may be code, tests, research notes or datasets manifests.

## Scientific contributions

A proposed method must include:
- a precise hypothesis;
- primary sources and source IDs;
- algorithm/equations and parameter definitions;
- expected failure modes;
- a baseline and ablation plan;
- a reproducible experiment card.

Do not submit unsupported claims or unverified benchmark numbers.

## Code contributions

- Keep pull requests narrowly scoped.
- Add unit tests for mathematical and state-transition invariants.
- Add integration tests for module boundaries.
- Add a deterministic smoke test when learner behaviour changes.
- Run formatting, linting, type checks and relevant tests.
- Update docs and source/data manifests.
- Never commit raw datasets, checkpoints or secrets.

## Pull request checklist

- [ ] Scope is consistent with project charter.
- [ ] Scientific claims have sources or are labelled hypotheses.
- [ ] Data license/terms have been reviewed if data is involved.
- [ ] Baselines and budgets are fair.
- [ ] Tests were run and results reported accurately.
- [ ] No evaluator/test-set leakage.
- [ ] Security/sandbox boundaries are preserved.
- [ ] Documentation and provenance are updated.
