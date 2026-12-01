"""Unit tests for M3 learning-progress exploration metric and strategy (T032)."""

from __future__ import annotations

from pathlib import Path

import pytest

from neurogenesis.config import ExperimentConfig, ExplorationConfig, LearnerConfig, PredictionConfig
from neurogenesis.experiments import run_experiment
from neurogenesis.learners import SNNQLearner, build_exploration_strategy


def test_learning_progress_exact_window_ema_formula_and_warmup() -> None:
    cfg = ExplorationConfig(
        strategy="learning_progress",
        intrinsic_scale=0.5,
        intrinsic_max=0.25,
        lp_window_size=3,
        lp_ema_alpha=0.5,
    )
    strat = build_exploration_strategy(cfg)

    # First 2W - 1 = 5 steps must return 0.0 (warm-up period).
    for loss in (0.8, 0.8, 0.8, 0.2, 0.2):
        assert strat.compute_intrinsic_reward(loss) == 0.0

    # At step 6 (old=[0.8, 0.8, 0.8], new=[0.2, 0.2, 0.2]), LP = 0.8 - 0.2 = 0.6.
    # Reward = min(0.25, 0.5 * 0.6) = 0.25 (capped).
    reward = strat.compute_intrinsic_reward(0.2)
    assert strat.last_learning_progress == pytest.approx(0.6, abs=1e-6)  # type: ignore[attr-defined]
    assert reward == pytest.approx(0.25, abs=1e-6)

    # Reverse step with non-overlapping windows where new > old -> LP clamped to 0.0.
    strat_rev = build_exploration_strategy(
        ExplorationConfig(
            strategy="learning_progress",
            intrinsic_scale=1.0,
            intrinsic_max=1.0,
            lp_window_size=2,
            lp_ema_alpha=0.2,
        )
    )
    for loss in (0.1, 0.1, 0.5, 0.5):
        out = strat_rev.compute_intrinsic_reward(loss)
    assert out == 0.0


def test_learning_progress_stays_zero_on_constant_noise_unlike_prediction_error() -> None:
    pe_strat = build_exploration_strategy(
        ExplorationConfig(strategy="prediction_error", intrinsic_scale=1.0, intrinsic_max=0.2)
    )
    lp_strat = build_exploration_strategy(
        ExplorationConfig(
            strategy="learning_progress",
            intrinsic_scale=1.0,
            intrinsic_max=0.2,
            lp_window_size=4,
            lp_ema_alpha=0.3,
        )
    )

    # Stationary unlearnable plateau MSE = 0.25.
    pe_rewards = [pe_strat.compute_intrinsic_reward(0.25) for _ in range(12)]
    lp_rewards = [lp_strat.compute_intrinsic_reward(0.25) for _ in range(12)]

    assert all(r == pytest.approx(0.2, abs=1e-6) for r in pe_rewards)
    assert all(r == 0.0 for r in lp_rewards)


def test_learning_progress_checkpoint_and_deterministic_run(tmp_path: Path) -> None:
    lp_cfg = ExplorationConfig(
        strategy="learning_progress",
        intrinsic_scale=0.5,
        intrinsic_max=0.08,
        lp_window_size=5,
        lp_ema_alpha=0.2,
    )
    pred_cfg = PredictionConfig(hidden_dim=16, learning_rate=0.005, eval_episodes=4)

    learner = SNNQLearner(
        observation_dim=6,
        action_count=4,
        prediction_config=pred_cfg,
        exploration_config=lp_cfg,
        seed=17,
    )
    for i in range(12):
        learner.observe(
            (0.0,) * 6,
            1,
            -0.02,
            (0.25, 0.0, 1.0, 0.0, 0.0, 1.0),
            False,
        )
        _ = i
    ckpt = tmp_path / "lp_learner.pt"
    learner.save(ckpt)
    restored = SNNQLearner.load(ckpt)
    assert restored.exploration_strategy == "learning_progress"
    assert restored.last_learning_progress == pytest.approx(
        learner.last_learning_progress, abs=1e-9
    )

    cfg = ExperimentConfig(
        experiment_id="EXP-T032-SMOKE",
        seed=101,
        split="train",
        episodes=10,
        output_dir=str(tmp_path / "runs"),
        learner=LearnerConfig(kind="snn_surrogate", prediction=pred_cfg, exploration=lp_cfg),
    )
    run_a = run_experiment(cfg, run_id="lp-a")
    run_b = run_experiment(cfg, run_id="lp-b")
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.total_intrinsic_reward == run_b.total_intrinsic_reward
    assert run_a.mean_return == run_b.mean_return
