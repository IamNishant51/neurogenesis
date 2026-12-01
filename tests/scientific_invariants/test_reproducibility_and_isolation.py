"""Scientific-invariant tests for determinism, split isolation, and module boundaries."""

from __future__ import annotations

import ast
from pathlib import Path

from neurogenesis.config import ExperimentConfig
from neurogenesis.environments import GridWorld
from neurogenesis.experiments import derive_seed, run_experiment


def test_same_seed_produces_identical_gridworld_transitions() -> None:
    actions = [1, 2, 2, 1, 0, 2, 1, 1, 2, 2]
    trajectories = []
    for _ in range(2):
        env = GridWorld(seed=42)
        obs = env.reset(seed=42)
        seq: list[tuple[object, ...]] = [(obs,)]
        for action in actions:
            res = env.step(action)
            seq.append((res.observation, res.reward, res.terminated, res.truncated))
            if res.terminated or res.truncated:
                break
        trajectories.append(seq)
    assert trajectories[0] == trajectories[1]


def test_same_seed_smoke_runs_are_bitwise_repeatable(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="EXP-INV-REPEAT",
        seed=42,
        episodes=15,
        output_dir=str(tmp_path),
    )
    run_a = run_experiment(cfg, run_id="repeat-a")
    run_b = run_experiment(cfg, run_id="repeat-b")

    assert run_a.config_hash == run_b.config_hash
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.mean_return == run_b.mean_return
    assert run_a.completion_rate == run_b.completion_rate
    assert (run_a.artifact_dir / "metrics_per_episode.csv").read_text(encoding="utf-8") == (
        run_b.artifact_dir / "metrics_per_episode.csv"
    ).read_text(encoding="utf-8")


def test_train_val_test_seed_namespaces_do_not_overlap() -> None:
    for base_seed in (0, 1, 42, 2026):
        derived = {
            derive_seed(base_seed, split, comp)
            for split in ("train", "val", "test")
            for comp in ("python", "environment", "learner")
        }
        assert len(derived) == 9


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def test_environment_and_learner_decoupling_invariants() -> None:
    for env_file in Path("neurogenesis/environments").glob("*.py"):
        imports = _imported_modules(env_file)
        assert not any(m.startswith("neurogenesis.learners") for m in imports), env_file
        assert not any(m.startswith("neurogenesis.experiments") for m in imports), env_file
        assert not any(m.startswith("neurogenesis.cli") for m in imports), env_file

    for learner_file in Path("neurogenesis/learners").glob("*.py"):
        imports = _imported_modules(learner_file)
        assert not any(m.startswith("neurogenesis.environments") for m in imports), learner_file
        assert not any(m.startswith("neurogenesis.experiments") for m in imports), learner_file
        assert not any(m.startswith("neurogenesis.cli") for m in imports), learner_file
