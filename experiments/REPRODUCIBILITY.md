# Reproducibility and Artifact Standard

## Required artifact bundle per completed run

```text
artifacts/<experiment-id>/<run-id>/
  manifest.yaml
  resolved_config.yaml
  environment.txt
  git.txt
  seeds.json
  metrics.json
  metrics_per_episode.csv
  logs/
  checkpoints/
  plots/
  data_manifest_refs.json
  checksums.sha256
```

Do not commit large checkpoints or datasets to Git. Store them in an approved local/external artifact location and record the URI and checksum. Never put private participant data in a public artifact store.

## Deterministic smoke test

Every meaningful change must run a small deterministic experiment with a fixed seed, short horizon and a checked-in synthetic fixture. The expected test checks invariants and output schema; do not hard-code a performance threshold based on one unstable seed.

## Repeatability levels

- **Bitwise reproducible:** identical outputs under a pinned environment; claim only if verified.
- **Statistically reproducible:** distribution of outcomes is consistent within defined uncertainty across seeds/hardware.
- **Conceptually reproducible:** exact result may differ, but the same protocol and qualitative conclusion are obtained.

Report which level applies.

## Artifact integrity

Hash configs, source manifests, datasets and checkpoints. The run manifest must contain the Git commit SHA and whether the working tree was dirty. If source or data changes, create a new run ID.
