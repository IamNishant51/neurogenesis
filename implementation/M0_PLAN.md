# M0 Implementation Plan — Reproducible Research Skeleton

## Objective
Establish the minimal, reproducible Python research skeleton for NeuroGenesis (T001–T008) on synthetic environments only, with strict separation between environment, learner, and evaluator, deterministic seeding, and full artifact provenance—without implementing spiking dynamics (M1+) or downloading external neuroscience data (M6).

## Modules (M0 Scope Only)
Following `implementation/PROJECT_STRUCTURE.md` with strict scope discipline (no M1+ speculative scaffolding):
- `pyproject.toml`, `uv.lock`, `.python-version`: `uv`-managed Python 3.11+ package (`neurogenesis`) with minimal runtime/dev dependencies (`pyyaml`, `pytest`, `ruff`, `mypy`; PyTorch/SNN libraries deferred unless needed, or verify whether pure stdlib + numpy/pyyaml suffices for M0 tabular/linear/rate baseline — verify compatibility in T001/T002).
- `neurogenesis/config/schema.py` & `load.py`: Typed dataclasses (`EnvironmentConfig`, `LearnerConfig`, `ExperimentConfig`) validated on load from YAML/JSON, with SHA-256 config hashing.
- `neurogenesis/experiments/seeds.py`: Deterministic seeding helper (`random`, plus `numpy`/`torch` if installed) and seed-namespace helpers keeping train/eval/test seeds disjoint.
- `neurogenesis/experiments/manifest.py`: Run manifest schema (`run_id`, `experiment_id`, `git_commit`, `git_dirty`, `config_hash`, `uv_lock_hash`, `seeds`, `runtime`, `status`) and structured JSONL logger.
- `neurogenesis/environments/gridworld.py`: Deterministic toy grid-world with documented discrete observation vector, discrete action space (`0..3`: up, right, down, left), scalar reward, step limit, deterministic reset/step via local `random.Random(seed)`, and no hidden test labels leaked to learners.
- `neurogenesis/learners/baselines.py`: Minimal policy interface (`Policy`) with `RandomPolicy` and a simple `TabularQLearner` (or linear/rate baseline) operating solely on observations and rewards.
- `neurogenesis/experiments/runner.py` & `neurogenesis/cli/main.py`: Smoke-run orchestrator and CLI writing the artifact bundle (`manifest.yaml`, `resolved_config.yaml`, `environment.txt`, `git.txt`, `seeds.json`, `metrics.json`, `metrics_per_episode.csv`, `logs/events.jsonl`, `checksums.sha256`) under `artifacts/<experiment-id>/<run-id>/`.
- `configs/experiments/smoke.yaml`: Checked-in deterministic smoke configuration.
- `.github/workflows/ci.yml`: CI running `ruff format --check`, `ruff check`, `mypy`, and `uv run pytest` (offline, no network/datasets).

## Acceptance Tests & Gates
1. **Unit tests (`tests/unit/`):** Config validation/hashing, seed determinism, manifest serialization, grid-world transition/boundary/reward logic, and policy action bounds/updates.
2. **Integration tests (`tests/integration/`):** End-to-end runner producing all required artifact files with valid checksums.
3. **Scientific-invariant & leakage tests (`tests/scientific_invariants/`):**
   - Same seed produces identical transition sequence and identical smoke-run metrics twice in a row.
   - Train and test seed namespaces are disjoint; learner never imports evaluator scoring or hidden environment internals.
4. **Smoke test (`tests/smoke/`):** Repeatable CLI smoke run completes offline with exit code 0.
5. **Quality gates:** `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, and `uv run mypy neurogenesis` all pass.

## Risks & Mitigations
- **Windows/Linux path & newline differences (CRLF vs LF):** Use `encoding="utf-8", newline="\n"` for generated manifests/logs/checksums and `pathlib.Path`.
- **Dependency bloat or CUDA/Python mismatch:** Keep M0 dependencies minimal and cross-platform (`pyyaml` + dev tools); defer heavy ML/SNN packages until M1 or pin only after checking compatibility.
- **Accidental nondeterminism:** Isolate RNG state per component (`random.Random(seed)`) instead of relying only on global RNG, and record platform/Python versions in every manifest.
- **Evaluator/learner coupling:** Keep metric aggregation in the runner/evaluator layer; learners only receive `(observation, reward, terminated, truncated)`.
