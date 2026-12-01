"""Integration tests for noise-seeking and reward-hacking diagnostics (T033)."""

from __future__ import annotations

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


def test_pure_noise_channel_separates_prediction_error_from_learning_progress(
    tmp_path: Path,
) -> None:
    # Unlearnable global noise channels induce persistent high error for PE,
    # whereas LP shrinks intrinsic bonus once error variance stabilizes.
    noisy_env = EnvironmentConfig(noise_dim=4, max_steps=30)
    pred_cfg = PredictionConfig(hidden_dim=16, learning_rate=0.005, eval_episodes=4)

    pe_summary = run_experiment(
        ExperimentConfig(
            experiment_id="EXP-T033-NOISE",
            seed=101,
            split="train",
            episodes=15,
            output_dir=str(tmp_path / "pe"),
            environment=noisy_env,
            learner=LearnerConfig(
                kind="snn_surrogate",
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy="prediction_error",
                    intrinsic_scale=1.0,
                    intrinsic_max=0.1,
                ),
            ),
        ),
        run_id="pe-noise",
    )
    lp_summary = run_experiment(
        ExperimentConfig(
            experiment_id="EXP-T033-NOISE",
            seed=101,
            split="train",
            episodes=15,
            output_dir=str(tmp_path / "lp"),
            environment=noisy_env,
            learner=LearnerConfig(
                kind="snn_surrogate",
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy="learning_progress",
                    intrinsic_scale=1.0,
                    intrinsic_max=0.1,
                    lp_window_size=10,
                    lp_ema_alpha=0.2,
                ),
            ),
        ),
        run_id="lp-noise",
    )

    assert pe_summary.mean_intrinsic_reward > lp_summary.mean_intrinsic_reward
    pe_metrics = json.loads((pe_summary.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    assert pe_metrics["noise_seeking_diagnostics"]["noise_dim"] == 4
    assert pe_metrics["noise_seeking_diagnostics"]["intrinsic_cap_violations"] == 0


def test_stochastic_tv_distractor_and_reward_hacking_guard(tmp_path: Path) -> None:
    # Place stochastic-TV distractor adjacent to start=(0,0) while goal=(4,4).
    tv_env = EnvironmentConfig(
        noise_dim=4,
        distractor_cell=(0, 1),
        max_steps=30,
    )
    pred_cfg = PredictionConfig(hidden_dim=16, learning_rate=0.005, eval_episodes=4)

    # Even with extreme intrinsic_scale=100.0, intrinsic reward is capped and
    # evaluator task metrics reflect ONLY true environment reward/goal progress.
    pe_tv = run_experiment(
        ExperimentConfig(
            experiment_id="EXP-T033-TV",
            seed=102,
            split="train",
            episodes=20,
            output_dir=str(tmp_path / "tv"),
            environment=tv_env,
            learner=LearnerConfig(
                kind="snn_surrogate",
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy="prediction_error",
                    intrinsic_scale=100.0,
                    intrinsic_max=0.05,
                ),
            ),
        ),
        run_id="tv-pe",
    )
    tv_metrics = json.loads((pe_tv.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    diag = tv_metrics["noise_seeking_diagnostics"]

    assert diag["distractor_cell"] == [0, 1]
    assert diag["distractor_visits"] > 0
    assert diag["distractor_visit_rate"] > 0.0
    assert diag["intrinsic_cap_violations"] == 0
    assert pe_tv.mean_intrinsic_reward <= 0.05 + 1e-6

    # Extrinsic mean_return cannot exceed goal_reward (<= 1.0) or spoof completion.
    assert pe_tv.mean_return <= 1.0
    if pe_tv.completion_rate == 0.0:
        assert pe_tv.mean_return < 0.0
        assert diag["intrinsic_without_progress"] is True
