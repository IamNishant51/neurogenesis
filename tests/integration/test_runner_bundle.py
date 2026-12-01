"""Integration tests for experiment runner and artifact bundle integrity."""

from __future__ import annotations

import json
from pathlib import Path

from neurogenesis.config import ExperimentConfig, LearnerConfig
from neurogenesis.experiments import file_sha256, run_experiment


def test_runner_produces_verified_artifact_bundle(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="EXP-INT-01",
        seed=123,
        split="train",
        episodes=5,
        output_dir=str(tmp_path),
        learner=LearnerConfig(kind="linear_rate"),
    )
    summary = run_experiment(cfg, run_id="int-run-1")
    expected_files = [
        "manifest.yaml",
        "resolved_config.yaml",
        "environment.txt",
        "git.txt",
        "seeds.json",
        "metrics.json",
        "metrics_per_episode.csv",
        "logs/events.jsonl",
        "checksums.sha256",
    ]
    for rel in expected_files:
        assert (summary.artifact_dir / rel).is_file(), f"Missing artifact file: {rel}"

    metrics = json.loads((summary.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["episodes"] == 5
    assert metrics["seed"] == 123

    # Verify every checksum line in checksums.sha256
    checksum_lines = (
        (summary.artifact_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    )
    assert len(checksum_lines) == len(expected_files) - 1
    for line in checksum_lines:
        digest, rel = line.split("  ", maxsplit=1)
        assert file_sha256(summary.artifact_dir / rel) == digest


def test_test_split_disables_learning_updates(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="EXP-INT-TESTSPLIT",
        seed=99,
        split="test",
        episodes=3,
        output_dir=str(tmp_path),
    )
    summary = run_experiment(cfg, run_id="eval-only")
    csv_lines = (
        (summary.artifact_dir / "metrics_per_episode.csv").read_text(encoding="utf-8").splitlines()
    )
    assert len(csv_lines) == 4  # header + 3 episodes
    for row in csv_lines[1:]:
        assert row.endswith(",0.0")
