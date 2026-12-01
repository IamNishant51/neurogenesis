"""Smoke tests for EXP-0002 preregistered card and M2 plasticity repeatability (T023)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from neurogenesis.config import (
    EnvironmentConfig,
    ExperimentConfig,
    LearnerConfig,
    PlasticityConfig,
    SNNConfig,
)
from neurogenesis.experiments import run_experiment


def test_exp0002_card_and_report_exist_with_required_protocol_fields() -> None:
    card_path = Path("experiments/cards/EXP-0002-m2-plasticity-comparison.yaml")
    report_path = Path("experiments/reports/EXP-0002-m2-plasticity-comparison.md")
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
    assert report_path.is_file()


def test_same_seed_plasticity_runs_reproduce_identical_weights_and_spikes(tmp_path: Path) -> None:
    snn_cfg = SNNConfig(hidden_size=32, num_steps=8, tau_m_ms=20.0, dt_ms=1.0, refractory_ms=2.0)
    for kind, rule in (("snn_stdp", "stdp"), ("snn_rstdp", "rstdp")):
        cfg = ExperimentConfig(
            experiment_id=f"EXP-0002-REPEAT-{rule.upper()}",
            seed=101,
            split="train",
            episodes=8,
            output_dir=str(tmp_path),
            environment=EnvironmentConfig(),
            learner=LearnerConfig(
                kind=kind,  # type: ignore[arg-type]
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                plasticity=PlasticityConfig(rule=rule, enabled=True),  # type: ignore[arg-type]
            ),
        )
        run_a = run_experiment(cfg, run_id=f"{rule}-a")
        run_b = run_experiment(cfg, run_id=f"{rule}-b")
        diag_a = json.loads(
            (run_a.artifact_dir / "neural_diagnostics.json").read_text(encoding="utf-8")
        )
        diag_b = json.loads(
            (run_b.artifact_dir / "neural_diagnostics.json").read_text(encoding="utf-8")
        )
        assert run_a.spike_train_digest is not None
        assert run_a.spike_train_digest == run_b.spike_train_digest
        assert run_a.transition_digest == run_b.transition_digest
        assert run_a.mean_return == run_b.mean_return
        assert diag_a["weights"] == diag_b["weights"]
        assert diag_a["stability"] == diag_b["stability"]
