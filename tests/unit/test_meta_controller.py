"""Unit tests for bounded slow-timescale meta-plasticity controller (T050)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neurogenesis.config import (
    ExperimentConfig,
    LearnerConfig,
    MemoryConfig,
    MetaBound,
    MetaControllerConfig,
    PlasticityConfig,
    SNNConfig,
)
from neurogenesis.experiments import run_experiment
from neurogenesis.learners import build_learner
from neurogenesis.meta import MetaController


def _sample_meta_config() -> LearnerConfig:
    return LearnerConfig(
        kind="snn_rstdp",
        learning_rate=0.01,
        plasticity=PlasticityConfig(
            rule="rstdp",
            enabled=True,
            eligibility_lr=0.05,
            tau_e_ms=100.0,
        ),
        memory=MemoryConfig(capacity=100, replay_steps=0),
        snn=SNNConfig(hidden_size=8, num_steps=4),
        meta=MetaControllerConfig(
            enabled=True,
            update_interval_episodes=3,
            regression_tolerance=0.02,
            bounds=(
                MetaBound("learning_rate", 0.005, 0.05, 0.005),
                MetaBound("eligibility_lr", 0.01, 0.2, 0.02),
                MetaBound("tau_e_ms", 20.0, 300.0, 25.0),
                MetaBound("replay_steps", 0, 2, 1),
            ),
        ),
    )


def test_out_of_whitelist_and_out_of_bounds_rejected() -> None:
    with pytest.raises(ValueError, match="META_PARAMETER_WHITELIST"):
        MetaBound("epsilon", 0.01, 0.5, 0.05)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="META_PARAMETER_WHITELIST"):
        MetaBound("hidden_size", 4, 64, 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hard limits"):
        MetaBound("learning_rate", 0.0, 2.0, 0.1)
    with pytest.raises(ValueError, match="integer-valued"):
        MetaBound("replay_steps", 0.0, 2.0, 0.5)
    with pytest.raises(ValueError, match="update_interval_episodes"):
        MetaControllerConfig(
            enabled=True,
            update_interval_episodes=1,
            bounds=(MetaBound("learning_rate", 0.01, 0.1, 0.01),),
        )

    cfg = _sample_meta_config()
    ctrl = MetaController(cfg, split="train")
    initial_params = ctrl.current_params

    for bad_param in ("epsilon", "hidden_size", "w_min", "code", "eval_episodes"):
        with pytest.raises(ValueError, match="out-of-whitelist"):
            ctrl.apply_proposal(
                bad_param,
                0.1,
                episode=0,
                step_index=10,
                signal_score=0.0,
                reason="invalid",
            )

    with pytest.raises(ValueError, match="out-of-bounds"):
        ctrl.apply_proposal(
            "learning_rate",
            0.5,
            episode=0,
            step_index=10,
            signal_score=0.0,
            reason="too_high",
        )
    with pytest.raises(ValueError, match="out-of-bounds"):
        ctrl.apply_proposal(
            "tau_e_ms",
            5.0,
            episode=0,
            step_index=10,
            signal_score=0.0,
            reason="too_low",
        )
    with pytest.raises(ValueError, match="integer"):
        ctrl.apply_proposal(
            "replay_steps",
            1.5,
            episode=0,
            step_index=10,
            signal_score=0.0,
            reason="non_int",
        )

    assert ctrl.current_params == initial_params
    assert ctrl.change_log == ()


def test_test_split_rejected_and_incumbent_stays_frozen() -> None:
    cfg = _sample_meta_config()
    with pytest.raises(ValueError, match="split='test'"):
        MetaController(cfg, split="test")

    ctrl = MetaController(cfg, split="train")
    with pytest.raises(ValueError, match="split='test'"):
        ctrl.record_episode(episode=0, step_index=10, score=0.5, eval_split="test")

    learner = build_learner(cfg, observation_dim=6, action_count=4, seed=7)
    # Slow timescale: episodes 0 and 1 do not trigger updates; episode 2 does.
    assert ctrl.record_episode(episode=0, step_index=10, score=0.1, learner=learner) is None
    assert ctrl.record_episode(episode=1, step_index=20, score=0.1, learner=learner) is None
    change = ctrl.record_episode(episode=2, step_index=30, score=0.1, learner=learner)
    assert change is not None
    assert change.before_value == 0.01
    assert change.after_value == 0.015
    assert change.parameter == "learning_rate"

    # Frozen incumbent config remains unchanged while active learner updated.
    assert ctrl.incumbent_config.learning_rate == 0.01
    assert ctrl.incumbent_config is cfg
    assert learner.learning_rate == 0.015  # type: ignore[attr-defined]

    # Regression triggers rollback to before_value with logged before/after.
    ctrl.record_episode(episode=3, step_index=40, score=-0.5, learner=learner)
    ctrl.record_episode(episode=4, step_index=50, score=-0.5, learner=learner)
    rollback = ctrl.record_episode(episode=5, step_index=60, score=-0.5, learner=learner)
    assert rollback is not None
    assert rollback.action == "rollback"
    assert rollback.before_value == 0.015
    assert rollback.after_value == 0.01
    assert learner.learning_rate == 0.01  # type: ignore[attr-defined]


def test_meta_controller_updates_rstdp_plasticity_params() -> None:
    cfg = _sample_meta_config()
    ctrl = MetaController(cfg, split="train")
    learner = build_learner(cfg, observation_dim=6, action_count=4, seed=11)
    ctrl.apply_proposal(
        "eligibility_lr",
        0.11,
        episode=3,
        step_index=40,
        signal_score=0.2,
        reason="unit_rstdp_eta",
        learner=learner,
    )
    ctrl.apply_proposal(
        "tau_e_ms",
        150.0,
        episode=6,
        step_index=80,
        signal_score=0.3,
        reason="unit_rstdp_tau",
        learner=learner,
    )
    assert learner.plasticity_config is not None  # type: ignore[attr-defined]
    assert learner.plasticity_config.eligibility_lr == 0.11  # type: ignore[attr-defined]
    assert learner.plasticity_config.tau_e_ms == 150.0  # type: ignore[attr-defined]
    assert learner._in_plasticity.config.eligibility_lr == 0.11  # type: ignore[attr-defined]
    assert learner._out_plasticity.config.tau_e_ms == 150.0  # type: ignore[attr-defined]
    assert ctrl.incumbent_config.plasticity is not None
    assert ctrl.incumbent_config.plasticity.eligibility_lr == 0.05
    assert ctrl.incumbent_config.plasticity.tau_e_ms == 100.0


def test_meta_controller_applies_to_rstdp_and_is_deterministic(tmp_path: Path) -> None:
    learner_cfg = LearnerConfig(
        kind="snn_surrogate",
        learning_rate=0.01,
        snn=SNNConfig(hidden_size=8, num_steps=4),
        memory=MemoryConfig(capacity=64, replay_steps=0),
        meta=MetaControllerConfig(
            enabled=True,
            update_interval_episodes=3,
            bounds=(
                MetaBound("replay_steps", 0, 1, 1),
                MetaBound("learning_rate", 0.005, 0.03, 0.005),
            ),
        ),
    )
    exp_cfg = ExperimentConfig(
        experiment_id="EXP-T050-REPEAT",
        seed=19,
        split="train",
        episodes=12,
        output_dir=str(tmp_path),
        learner=learner_cfg,
    )
    run_a = run_experiment(exp_cfg, run_id="meta-a")
    run_b = run_experiment(exp_cfg, run_id="meta-b")

    assert run_a.meta_change_count == run_b.meta_change_count >= 2
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.replay_steps == run_b.replay_steps > 0
    metrics_a = json.loads((run_a.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics_b = json.loads((run_b.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_a["meta_summary"] == metrics_b["meta_summary"]
