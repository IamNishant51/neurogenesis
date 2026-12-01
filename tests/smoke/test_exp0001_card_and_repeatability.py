"""Tests for preregistered EXP-0001 experiment card and SNN same-seed repeatability (T013)."""

from __future__ import annotations

from pathlib import Path

import yaml

from neurogenesis.config import EnvironmentConfig, ExperimentConfig, LearnerConfig, SNNConfig
from neurogenesis.experiments import run_experiment


def test_exp0001_card_has_required_protocol_fields() -> None:
    card_path = Path("experiments/cards/EXP-0001-m1-snn-baseline.yaml")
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


def test_same_seed_snn_runs_reproduce_identical_spikes_and_metrics(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="EXP-0001-REPEAT",
        seed=101,
        split="train",
        episodes=10,
        output_dir=str(tmp_path),
        environment=EnvironmentConfig(),
        learner=LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            discount=0.95,
            epsilon=0.1,
            snn=SNNConfig(hidden_size=32, num_steps=8, tau_m_ms=20.0, dt_ms=1.0),
        ),
    )
    run_a = run_experiment(cfg, run_id="repeat-a")
    run_b = run_experiment(cfg, run_id="repeat-b")

    assert run_a.spike_train_digest is not None
    assert run_a.spike_train_digest == run_b.spike_train_digest
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.mean_return == run_b.mean_return
    assert run_a.completion_rate == run_b.completion_rate
