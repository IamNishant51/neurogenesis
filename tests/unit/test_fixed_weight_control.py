"""Unit and bundle tests for the fixed-weight control condition (T020)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from neurogenesis.config import (
    ExperimentConfig,
    LearnerConfig,
    PlasticityConfig,
    SNNConfig,
    load_config,
)
from neurogenesis.experiments import run_experiment
from neurogenesis.learners import SNNQLearner, build_learner


def test_fixed_weight_control_config_validation_and_yaml_loading(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="enabled=False"):
        PlasticityConfig(rule="fixed", enabled=True)

    valid = PlasticityConfig(rule="fixed", enabled=False)
    cfg = LearnerConfig(kind="snn_fixed", plasticity=valid)
    assert cfg.plasticity == valid

    yaml_path = tmp_path / "fixed.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "experiment_id": "EXP-FIXED-YAML",
                "seed": 9,
                "episodes": 2,
                "learner": {
                    "kind": "snn_fixed",
                    "learning_rate": 0.01,
                    "plasticity": {"rule": "fixed", "enabled": False},
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_config(yaml_path)
    assert loaded.learner.plasticity == valid


def test_fixed_weight_control_freezes_all_parameters_across_rewards() -> None:
    snn_cfg = SNNConfig(hidden_size=12, num_steps=6, dt_ms=1.0)
    fixed = build_learner(
        LearnerConfig(
            kind="snn_fixed",
            learning_rate=0.05,
            snn=snn_cfg,
            plasticity=PlasticityConfig(rule="fixed", enabled=False),
        ),
        observation_dim=6,
        action_count=4,
        seed=123,
    )
    surrogate = build_learner(
        LearnerConfig(kind="snn_surrogate", learning_rate=0.05, snn=snn_cfg),
        observation_dim=6,
        action_count=4,
        seed=123,
    )
    assert isinstance(fixed, SNNQLearner)
    assert isinstance(surrogate, SNNQLearner)
    assert fixed.plasticity_rule == "fixed"
    assert fixed.is_plastic is False
    assert all(not p.requires_grad for p in fixed.network.parameters())

    # Paired initialization guarantee for matched-seed comparisons.
    initial_snapshot: dict[str, torch.Tensor] = {}
    for (name, p_fixed), (_, p_surr) in zip(
        fixed.network.named_parameters(), surrogate.network.named_parameters(), strict=True
    ):
        assert torch.equal(p_fixed, p_surr)
        initial_snapshot[name] = p_fixed.detach().clone()

    obs_seq = [
        (0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
        (0.25, 0.0, 1.0, 0.0, 0.75, 1.0),
        (0.5, 0.25, 1.0, 1.0, 0.5, 0.75),
    ]
    for reward in (-10.0, -0.02, 1.0, 25.0):
        fixed.reset_episode()
        for idx, obs in enumerate(obs_seq):
            nxt = obs_seq[(idx + 1) % len(obs_seq)]
            action = fixed.act(obs)
            fixed.observe(obs, action, reward, nxt, terminated=(reward > 0.5))
            trace = fixed.last_step_trace()
            assert trace is not None
            assert trace[2] == 0.0

    for name, p_fixed in fixed.network.named_parameters():
        assert p_fixed.grad is None
        assert torch.equal(p_fixed, initial_snapshot[name])


def test_fixed_weight_control_artifact_diagnostics_show_zero_updates(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="EXP-FIXED-CTRL",
        seed=31,
        split="train",
        episodes=5,
        output_dir=str(tmp_path),
        learner=LearnerConfig(
            kind="snn_fixed",
            learning_rate=0.05,
            snn=SNNConfig(hidden_size=12, num_steps=6, dt_ms=1.0),
            plasticity=PlasticityConfig(rule="fixed", enabled=False),
        ),
    )
    summary = run_experiment(cfg, run_id="fixed-ctrl")
    diag = json.loads((summary.artifact_dir / "neural_diagnostics.json").read_text("utf-8"))
    assert diag["weights"]["plasticity_rule"] == "fixed"
    assert diag["weights"]["is_plastic"] is False
    assert diag["weights"]["mean_update_norm"] == 0.0
    assert diag["weights"]["update_frequency"] == 0.0
    assert diag["weights"]["initial"] == diag["weights"]["final"]
