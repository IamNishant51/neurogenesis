# Maintenance and Project Operations

## Routine checks

Before each experiment:
- verify clean Git state or record dirty state;
- confirm dependency lock and environment metadata;
- validate config schema;
- verify dataset manifests and access terms;
- run unit tests and deterministic smoke test;
- check disk/RAM/VRAM availability and configured limits.

After each experiment:
- verify run manifest and checksums;
- inspect failure/NaN/divergence flags;
- export per-seed metrics;
- back up required artifacts to an approved location;
- update experiment status and report.

## Dependency maintenance

- Upgrade one dependency group at a time.
- Review release notes, Python/CUDA compatibility and license changes.
- Run full tests and a known baseline experiment before merging.
- Record any metric changes caused by dependency updates.

## Model/checkpoint lifecycle

- Store checkpoint metadata with code commit, config hash, task/environment version and seeds.
- Never overwrite the incumbent checkpoint in place.
- Maintain named immutable baseline snapshots.
- Use explicit schema migrations for model state and memory formats.
- Test checkpoint loading from the previous supported schema.

## Documentation maintenance

When architecture, equations, metrics, data sources or commands change, update all linked documents. Keep `AGENTS.md` concise enough to be loaded by agents, but preserve detailed procedures in linked documents. Update `research/SOURCES.yaml` whenever a new source supports a decision.

## Releases

A release requires a human-approved tag, reproducibility bundle, changelog, dependency lock, security review and explicit statement of what has been demonstrated. No release may claim AGI, consciousness or human-brain equivalence.
