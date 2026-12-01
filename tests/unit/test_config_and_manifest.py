"""Unit tests for config validation, seeding, manifest, and structured logging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from neurogenesis.config import EnvironmentConfig, ExperimentConfig, LearnerConfig, load_config
from neurogenesis.experiments import StructuredLogger, build_run_manifest, set_global_seeds


def test_smoke_yaml_loads_and_hashes_deterministically() -> None:
    cfg_a = load_config(Path("configs/experiments/smoke.yaml"))
    cfg_b = load_config(Path("configs/experiments/smoke.yaml"))
    assert cfg_a == cfg_b
    assert cfg_a.config_hash() == cfg_b.config_hash()
    assert len(cfg_a.config_hash()) == 64


def test_invalid_configs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="distinct"):
        EnvironmentConfig(start=(0, 0), goal=(0, 0))
    with pytest.raises(ValueError, match="overlap"):
        EnvironmentConfig(obstacles=((4, 4),))
    with pytest.raises(ValueError, match="non-negative"):
        ExperimentConfig(seed=-1)
    with pytest.raises(ValueError, match="epsilon"):
        LearnerConfig(epsilon=1.5)


def test_manifest_and_structured_logger(tmp_path: Path) -> None:
    seeds = set_global_seeds(17, "train")
    manifest = build_run_manifest(
        run_id="unit-run",
        experiment_id="EXP-UNIT",
        split="train",
        config_hash="abc123",
        seeds=seeds,
    )
    manifest_path = tmp_path / "manifest.yaml"
    manifest.save_yaml(manifest_path)
    loaded = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert loaded["run_id"] == "unit-run"
    assert loaded["seeds"] == seeds

    log_path = tmp_path / "events.jsonl"
    with StructuredLogger(log_path) as logger:
        logger.log("unit_event", value=42)
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["event"] == "unit_event"
    assert record["value"] == 42
