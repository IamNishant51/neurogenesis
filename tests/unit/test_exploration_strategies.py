"""Unit tests for switchable T031 exploration strategies and intrinsic capping."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from neurogenesis.config import (
    EnvironmentConfig,
    ExperimentConfig,
    ExplorationConfig,
    LearnerConfig,
    PredictionConfig,
)
from neurogenesis.experiments import run_experiment
from neurogenesis.learners import SNNQLearner, build_exploration_strategy


def test_exploration_strategy_intrinsic_caps_and_isolation() -> None:
    rand_strat = build_exploration_strategy(ExplorationConfig(strategy="random"))
    rew_strat = build_exploration_strategy(ExplorationConfig(strategy="reward_only"))
    pe_strat = build_exploration_strategy(
        ExplorationConfig(strategy="prediction_error", intrinsic_scale=0.5, intrinsic_max=0.05)
    )

    assert rand_strat.compute_intrinsic_reward(10.0) == 0.0
    assert rew_strat.compute_intrinsic_reward(10.0) == 0.0
    assert pe_strat.compute_intrinsic_reward(None) == 0.0
    assert pe_strat.compute_intrinsic_reward(-1.0) == 0.0
    assert pe_strat.compute_intrinsic_reward(0.04) == 0.02
    assert pe_strat.compute_intrinsic_reward(10.0) == 0.05


def test_switchable_conditions_matched_budget_and_extrinsic_separation(tmp_path: Path) -> None:
    pred_cfg = PredictionConfig(hidden_dim=16, learning_rate=0.005, eval_episodes=4)
    summaries = {}
    for strategy in ("random", "reward_only", "prediction_error"):
        exp_cfg = ExplorationConfig(
            strategy=strategy,
            intrinsic_scale=0.5,
            intrinsic_max=0.08,
        )
        cfg = ExperimentConfig(
            experiment_id="EXP-T031-TEST",
            seed=101,
            split="train",
            episodes=10,
            output_dir=str(tmp_path / strategy),
            environment=EnvironmentConfig(),
            learner=LearnerConfig(
                kind="snn_surrogate",
                prediction=pred_cfg,
                exploration=exp_cfg,
            ),
        )
        summary = run_experiment(cfg, run_id="run-1")
        summaries[strategy] = summary

        # Verify evaluator never leaks intrinsic reward into extrinsic mean_return.
        rows = list(
            csv.DictReader(
                (summary.artifact_dir / "metrics_per_episode.csv").open("r", encoding="utf-8")
            )
        )
        for row in rows:
            steps = int(row["steps"])
            assert float(row["intrinsic_return"]) <= 0.08 * steps + 1e-6
            expected_max_ext = 1.0 if int(row["reached_goal"]) else -0.02 * steps
            assert float(row["total_return"]) <= expected_max_ext + 1e-6

    assert summaries["random"].total_intrinsic_reward == 0.0
    assert summaries["reward_only"].total_intrinsic_reward == 0.0
    assert summaries["prediction_error"].total_intrinsic_reward > 0.0
    assert summaries["prediction_error"].mean_intrinsic_reward <= 0.08

    # Repeatability of prediction_error condition on identical seed.
    repeat = run_experiment(
        ExperimentConfig(
            experiment_id="EXP-T031-TEST",
            seed=101,
            split="train",
            episodes=10,
            output_dir=str(tmp_path / "repeat"),
            environment=EnvironmentConfig(),
            learner=LearnerConfig(
                kind="snn_surrogate",
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy="prediction_error",
                    intrinsic_scale=0.5,
                    intrinsic_max=0.08,
                ),
            ),
        ),
        run_id="run-2",
    )
    assert repeat.transition_digest == summaries["prediction_error"].transition_digest
    assert repeat.total_intrinsic_reward == summaries["prediction_error"].total_intrinsic_reward

    metrics_json = json.loads(
        (summaries["prediction_error"].artifact_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics_json["exploration_strategy"] == "prediction_error"


def test_snn_learner_checkpoint_preserves_exploration_strategy(tmp_path: Path) -> None:
    learner = SNNQLearner(
        observation_dim=6,
        action_count=4,
        exploration_config=ExplorationConfig(strategy="prediction_error"),
        seed=9,
    )
    ckpt = tmp_path / "explore.pt"
    learner.save(ckpt)
    restored = SNNQLearner.load(ckpt)
    assert restored.exploration_strategy == "prediction_error"
    assert restored.predictor is not None
