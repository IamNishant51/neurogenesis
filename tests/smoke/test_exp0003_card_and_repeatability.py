"""Smoke tests for EXP-0003 preregistered card and M3 repeatability (T033)."""

from __future__ import annotations

from pathlib import Path

import yaml

from neurogenesis.config import (
    EnvironmentConfig,
    ExperimentConfig,
    ExplorationConfig,
    ExplorationKind,
    LearnerConfig,
    PredictionConfig,
    SNNConfig,
)
from neurogenesis.experiments import run_experiment


def test_exp0003_card_and_report_exist_with_required_protocol_fields() -> None:
    card_path = Path("experiments/cards/EXP-0003-m3-prediction-curiosity.yaml")
    report_path = Path("experiments/reports/EXP-0003-m3-prediction-curiosity.md")
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    for key in (
        "id",
        "status",
        "question",
        "hypothesis",
        "baselines",
        "primary_metrics",
        "seeds",
        "analysis_plan",
    ):
        assert key in card
    assert len(card["seeds"]) >= 5
    assert "snn_fixed" in card["baselines"]
    assert "snn_surrogate" in card["baselines"]
    assert report_path.is_file()


def test_same_seed_exploration_runs_reproduce_identical_metrics_and_digests(
    tmp_path: Path,
) -> None:
    snn_cfg = SNNConfig(hidden_size=32, num_steps=8, tau_m_ms=20.0, dt_ms=1.0, refractory_ms=2.0)
    pred_cfg = PredictionConfig(hidden_dim=16, learning_rate=0.005, eval_episodes=4)
    strategies: tuple[ExplorationKind, ...] = ("prediction_error", "learning_progress")
    for strategy in strategies:
        cfg = ExperimentConfig(
            experiment_id=f"EXP-0003-REPEAT-{strategy.upper()}",
            seed=101,
            split="train",
            episodes=8,
            output_dir=str(tmp_path),
            environment=EnvironmentConfig(),
            learner=LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy=strategy,
                    intrinsic_scale=0.5,
                    intrinsic_max=0.08,
                    lp_window_size=5,
                    lp_ema_alpha=0.2,
                ),
            ),
        )
        run_a = run_experiment(cfg, run_id=f"{strategy}-a")
        run_b = run_experiment(cfg, run_id=f"{strategy}-b")
        assert run_a.transition_digest == run_b.transition_digest
        assert run_a.spike_train_digest == run_b.spike_train_digest
        assert run_a.mean_return == run_b.mean_return
        assert run_a.completion_rate == run_b.completion_rate
        assert run_a.heldout_val_prediction_mse == run_b.heldout_val_prediction_mse
        assert run_a.heldout_test_prediction_mse == run_b.heldout_test_prediction_mse
        assert run_a.total_intrinsic_reward == run_b.total_intrinsic_reward
