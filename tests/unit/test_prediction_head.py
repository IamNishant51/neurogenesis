"""Unit tests for next-state prediction head and zero test leakage (T030)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from neurogenesis.config import EnvironmentConfig, ExperimentConfig, LearnerConfig, PredictionConfig
from neurogenesis.experiments import (
    collect_split_transitions,
    evaluate_heldout_prediction,
    run_experiment,
)
from neurogenesis.learners import NextStatePredictor, SNNQLearner


def test_predictor_learns_on_train_split_and_reduces_heldout_mse() -> None:
    env_cfg = EnvironmentConfig()
    pred_cfg = PredictionConfig(hidden_dim=32, learning_rate=0.005, eval_episodes=8)
    predictor = NextStatePredictor(state_dim=6, action_count=4, obs_dim=6, config=pred_cfg, seed=7)

    val_before = predictor.evaluate_transitions(
        collect_split_transitions(env_cfg, 42, "val", episodes=8)
    )
    test_before = predictor.evaluate_transitions(
        collect_split_transitions(env_cfg, 42, "test", episodes=8)
    )

    train_transitions = collect_split_transitions(env_cfg, 42, "train", episodes=25)
    for _ in range(3):
        for obs, action, next_obs in train_transitions:
            predictor.update(obs, action, next_obs, split="train")

    val_after = predictor.evaluate_transitions(
        collect_split_transitions(env_cfg, 42, "val", episodes=8)
    )
    test_after = predictor.evaluate_transitions(
        collect_split_transitions(env_cfg, 42, "test", episodes=8)
    )

    assert predictor.trained_splits == ("train",)
    assert val_after < val_before * 0.25
    assert test_after < test_before * 0.25


def test_no_val_or_test_data_leaks_into_predictor_weights() -> None:
    env_cfg = EnvironmentConfig()
    predictor = NextStatePredictor(
        state_dim=6,
        action_count=4,
        obs_dim=6,
        config=PredictionConfig(hidden_dim=16, learning_rate=0.01, eval_episodes=5),
        seed=11,
    )
    train_transitions = collect_split_transitions(env_cfg, 101, "train", episodes=10)
    val_transitions = collect_split_transitions(env_cfg, 101, "val", episodes=5)
    test_transitions = collect_split_transitions(env_cfg, 101, "test", episodes=5)

    assert train_transitions != val_transitions
    assert train_transitions != test_transitions
    assert val_transitions != test_transitions

    for obs, action, next_obs in train_transitions:
        predictor.update(obs, action, next_obs, split="train")

    weights_before = {k: v.detach().clone() for k, v in predictor.state_dict().items()}
    updates_before = predictor.update_count

    with pytest.raises(ValueError, match="split='train'"):
        predictor.update(val_transitions[0][0], val_transitions[0][1], [99.0] * 6, split="val")
    with pytest.raises(ValueError, match="split='train'"):
        predictor.update(test_transitions[0][0], test_transitions[0][1], [99.0] * 6, split="test")

    # Adversarial extreme target during read-only evaluation must leave weights untouched.
    _ = predictor.evaluate_transitions([([0.0] * 6, 0, [1000.0] * 6)])
    _ = evaluate_heldout_prediction(predictor, env_cfg, 101, eval_episodes=5)

    assert predictor.update_count == updates_before
    assert predictor.trained_splits == ("train",)
    for name, before_tensor in weights_before.items():
        assert torch.equal(predictor.state_dict()[name], before_tensor)


def test_run_experiment_reports_heldout_prediction_mse_and_checkpoints_roundtrip(
    tmp_path: Path,
) -> None:
    pred_cfg = PredictionConfig(hidden_dim=24, learning_rate=0.01, eval_episodes=5)
    learner = SNNQLearner(
        observation_dim=6,
        action_count=4,
        prediction_config=pred_cfg,
        trainable=False,
        seed=5,
    )
    assert learner.predictor is not None
    learner.predictor.update([0.0] * 6, 1, [0.25, 0.0, 1.0, 0.0, 0.0, 1.0], split="train")
    ckpt = tmp_path / "snn_pred.pt"
    learner.save(ckpt)
    restored = SNNQLearner.load(ckpt)
    assert restored.predictor is not None
    assert torch.equal(
        learner.predictor.predict([0.0] * 6, 1),
        restored.predictor.predict([0.0] * 6, 1),
    )

    cfg = ExperimentConfig(
        experiment_id="EXP-T030-SMOKE",
        seed=101,
        split="train",
        episodes=15,
        output_dir=str(tmp_path / "runs"),
        learner=LearnerConfig(kind="snn_surrogate", prediction=pred_cfg),
    )
    run_a = run_experiment(cfg, run_id="pred-a")
    run_b = run_experiment(cfg, run_id="pred-b")
    assert run_a.heldout_val_prediction_mse is not None
    assert run_a.heldout_test_prediction_mse is not None
    assert run_a.heldout_val_prediction_mse == run_b.heldout_val_prediction_mse
    assert run_a.heldout_test_prediction_mse == run_b.heldout_test_prediction_mse

    metrics_json = json.loads((run_a.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "heldout_val_prediction_mse" in metrics_json
    assert "heldout_test_prediction_mse" in metrics_json
    assert "train_prediction_mse" not in metrics_json
