"""Unit tests for LearnerConfig.post_phase0_trunk_lr_scale, boundary switching, and checkpoints."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from neurogenesis.config import (
    ExperimentConfig,
    LearnerConfig,
    MemoryConfig,
    PlasticityConfig,
    SNNConfig,
    TaskContextConfig,
)
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence
from neurogenesis.learners import SNNQLearner, build_learner


def test_post_phase0_trunk_lr_scale_validation_and_legacy_config_hash() -> None:
    assert LearnerConfig().post_phase0_trunk_lr_scale == 1.0

    for bad_val in (True, False, 0.0, -0.1, 1.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="post_phase0_trunk_lr_scale"):
            LearnerConfig(kind="snn_surrogate", post_phase0_trunk_lr_scale=bad_val)

    for non_surrogate_kind in (
        "random",
        "tabular_q",
        "linear_rate",
        "snn_fixed",
        "snn_stdp",
        "snn_rstdp",
    ):
        kwargs: dict[str, object] = {
            "kind": non_surrogate_kind,
            "post_phase0_trunk_lr_scale": 0.1,
        }
        if non_surrogate_kind == "snn_stdp":
            kwargs["plasticity"] = PlasticityConfig(rule="stdp", enabled=True)
        elif non_surrogate_kind == "snn_rstdp":
            kwargs["plasticity"] = PlasticityConfig(rule="rstdp", enabled=True)
        with pytest.raises(ValueError, match="post_phase0_trunk_lr_scale != 1.0"):
            LearnerConfig(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="cannot be set simultaneously"):
        LearnerConfig(kind="snn_surrogate", trunk_lr_scale=0.1, post_phase0_trunk_lr_scale=0.1)

    cfg_default = ExperimentConfig(
        experiment_id="HASH-CHECK",
        seed=42,
        learner=LearnerConfig(
            kind="tabular_q",
            memory=MemoryConfig(
                capacity=450, eviction_policy="fifo", replay_policy="task_balanced"
            ),
        ),
    )
    assert "post_phase0_trunk_lr_scale" not in cfg_default.to_dict()["learner"]
    assert (
        cfg_default.config_hash()
        == "58eb1eebbf16fcf94a772f511523a2873ec06d18c4dd131dbf64356462b34a17"
    )

    cfg_snn_1 = ExperimentConfig(
        learner=LearnerConfig(kind="snn_surrogate", post_phase0_trunk_lr_scale=1.0)
    )
    cfg_snn_01 = ExperimentConfig(
        learner=LearnerConfig(kind="snn_surrogate", post_phase0_trunk_lr_scale=0.1)
    )
    assert "post_phase0_trunk_lr_scale" not in cfg_snn_1.to_dict()["learner"]
    assert cfg_snn_01.to_dict()["learner"]["post_phase0_trunk_lr_scale"] == 0.1
    assert cfg_snn_1.config_hash() != cfg_snn_01.config_hash()


def test_post_phase0_boundary_lr_switching_once_and_head_isolation() -> None:
    unconsolidated = build_learner(
        LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            snn=SNNConfig(hidden_size=16, num_steps=4),
            context=TaskContextConfig(mode="task_head", num_tasks=3),
        ),
        observation_dim=6,
        action_count=4,
        seed=23,
    )
    assert isinstance(unconsolidated, SNNQLearner)
    assert unconsolidated._optimizer is not None
    assert len(unconsolidated._optimizer.param_groups) == 1
    assert unconsolidated.cross_phase0_boundary() is False
    assert len(unconsolidated._optimizer.param_groups) == 1
    assert math.isclose(float(unconsolidated._optimizer.param_groups[0]["lr"]), 0.01, rel_tol=1e-12)

    step0_slow = build_learner(
        LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            snn=SNNConfig(hidden_size=16, num_steps=4),
            context=TaskContextConfig(mode="task_head", num_tasks=3),
            trunk_lr_scale=0.1,
            post_phase0_trunk_lr_scale=1.0,
        ),
        observation_dim=6,
        action_count=4,
        seed=23,
    )
    assert isinstance(step0_slow, SNNQLearner)
    assert step0_slow._optimizer is not None
    assert len(step0_slow._optimizer.param_groups) == 2
    assert math.isclose(float(step0_slow._optimizer.param_groups[0]["lr"]), 0.001, rel_tol=1e-12)
    assert step0_slow.cross_phase0_boundary() is False
    assert math.isclose(float(step0_slow._optimizer.param_groups[0]["lr"]), 0.001, rel_tol=1e-12)
    assert math.isclose(float(step0_slow._optimizer.param_groups[1]["lr"]), 0.01, rel_tol=1e-12)

    postp0 = build_learner(
        LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            snn=SNNConfig(hidden_size=16, num_steps=4),
            context=TaskContextConfig(mode="task_head", num_tasks=3),
            trunk_lr_scale=1.0,
            post_phase0_trunk_lr_scale=0.1,
        ),
        observation_dim=6,
        action_count=4,
        seed=23,
    )
    assert isinstance(postp0, SNNQLearner)
    assert postp0._optimizer is not None
    assert len(postp0._optimizer.param_groups) == 2
    assert math.isclose(float(postp0._optimizer.param_groups[0]["lr"]), 0.01, rel_tol=1e-12)
    assert math.isclose(float(postp0._optimizer.param_groups[1]["lr"]), 0.01, rel_tol=1e-12)
    assert postp0.phase0_boundary_crossed is False

    # Phase 0 step uses full 0.01 fc_in LR and leaves inactive task heads untouched.
    obs = (1.0, 0.5, 1.0, 0.25, 0.5, 1.0)
    nxt = (0.25, 0.0, 1.0, 0.0, 0.0, 0.0)
    extra_heads = [h for h in postp0.network.extra_heads if isinstance(h, torch.nn.Linear)]
    inactive_before = [h.weight.detach().clone() for h in extra_heads]
    unconsolidated.set_task_context(0)
    postp0.set_task_context(0)
    unconsolidated.act(obs)
    postp0.act(obs)
    unconsolidated.observe(obs, 1, 1.0, nxt, False)
    postp0.observe(obs, 1, 1.0, nxt, False)
    assert torch.allclose(postp0.network.fc_in.weight, unconsolidated.network.fc_in.weight)
    assert torch.allclose(postp0.network.fc_out.weight, unconsolidated.network.fc_out.weight)
    for head, w_prev in zip(extra_heads, inactive_before, strict=True):
        assert head.weight.grad is None or torch.equal(
            head.weight.grad, torch.zeros_like(head.weight)
        )
        assert torch.equal(head.weight, w_prev)

    # Boundary fires exactly once, scaling fc_in to 0.001 while heads remain at 0.01.
    assert postp0.cross_phase0_boundary() is True
    assert postp0.phase0_boundary_crossed is True
    assert math.isclose(float(postp0._optimizer.param_groups[0]["lr"]), 0.001, rel_tol=1e-12)
    assert math.isclose(float(postp0._optimizer.param_groups[1]["lr"]), 0.01, rel_tol=1e-12)
    assert postp0.cross_phase0_boundary() is False
    assert math.isclose(float(postp0._optimizer.param_groups[0]["lr"]), 0.001, rel_tol=1e-12)

    # Active head 1 updates while head 0 and head 2 remain untouched after boundary.
    fc_out_before = postp0.network.fc_out.weight.detach().clone()
    head2_before = extra_heads[1].weight.detach().clone()
    postp0.set_task_context(1)
    postp0.act(obs)
    postp0.observe(obs, 2, 1.0, nxt, False)
    assert torch.equal(postp0.network.fc_out.weight, fc_out_before)
    assert torch.equal(extra_heads[1].weight, head2_before)
    assert postp0.network.fc_out.weight.grad is None or torch.equal(
        postp0.network.fc_out.weight.grad, torch.zeros_like(postp0.network.fc_out.weight)
    )


def test_continual_boundary_fires_once_and_not_for_scratch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[int] = []
    orig_cross = SNNQLearner.cross_phase0_boundary

    def _spy_cross(self: SNNQLearner) -> bool:
        fired = orig_cross(self)
        if fired:
            calls.append(id(self))
        return fired

    monkeypatch.setattr(SNNQLearner, "cross_phase0_boundary", _spy_cross)
    cfg = LearnerConfig(
        kind="snn_surrogate",
        learning_rate=0.01,
        snn=SNNConfig(hidden_size=16, num_steps=4),
        context=TaskContextConfig(mode="task_head", num_tasks=3),
        post_phase0_trunk_lr_scale=0.1,
    )
    run_continual_sequence(
        cfg,
        experiment_id="EXP-0013-UNIT-BOUNDARY",
        seed=101,
        episodes_per_phase=2,
        eval_episodes=1,
        tasks=default_continual_tasks(),
        output_dir=tmp_path,
        run_id="boundary-once",
    )
    # 3 continual phases -> boundary switch fires once on continual learner, never on scratch.
    assert len(calls) == 1


def test_post_phase0_checkpoint_compat_and_resume(tmp_path: Path) -> None:
    obs = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    nxt = (0.25, 0.0, 1.0, 0.0, 0.0, 0.0)
    learner = SNNQLearner(
        observation_dim=6,
        action_count=4,
        snn_config=SNNConfig(hidden_size=16, num_steps=4),
        learning_rate=0.01,
        num_heads=3,
        post_phase0_trunk_lr_scale=0.1,
        seed=19,
    )
    learner.set_task_context(0)
    learner.act(obs)
    learner.observe(obs, 2, 0.5, nxt, False)

    # Pre-boundary save/load preserves 0.01 LR and uncrossed flag.
    pre_ckpt = learner.save(tmp_path / "pre_boundary.pt")
    pre_restored = SNNQLearner.load(pre_ckpt)
    assert pre_restored.post_phase0_trunk_lr_scale == 0.1
    assert pre_restored.phase0_boundary_crossed is False
    assert pre_restored._optimizer is not None
    assert math.isclose(float(pre_restored._optimizer.param_groups[0]["lr"]), 0.01, rel_tol=1e-12)
    assert pre_restored.cross_phase0_boundary() is True
    assert math.isclose(float(pre_restored._optimizer.param_groups[0]["lr"]), 0.001, rel_tol=1e-12)

    # Cross boundary on original learner, then save/load post-boundary resume.
    assert learner.cross_phase0_boundary() is True
    post_ckpt = learner.save(tmp_path / "post_boundary.pt")
    post_restored = SNNQLearner.load(post_ckpt)
    assert post_restored.post_phase0_trunk_lr_scale == 0.1
    assert post_restored.phase0_boundary_crossed is True
    assert post_restored._optimizer is not None
    assert len(post_restored._optimizer.param_groups) == 2
    assert math.isclose(float(post_restored._optimizer.param_groups[0]["lr"]), 0.001, rel_tol=1e-12)
    assert math.isclose(float(post_restored._optimizer.param_groups[1]["lr"]), 0.01, rel_tol=1e-12)
    assert post_restored.cross_phase0_boundary() is False

    learner.observe_replay(obs, 1, -0.02, nxt, False, task_index=0)
    post_restored.observe_replay(obs, 1, -0.02, nxt, False, task_index=0)
    for p_a, p_b in zip(
        learner.network.parameters(), post_restored.network.parameters(), strict=True
    ):
        assert torch.equal(p_a, p_b)

    # Legacy EXP-0012 checkpoint without post_phase0_trunk_lr_scale / split_trunk_param_groups
    legacy_slow = SNNQLearner(
        observation_dim=6,
        action_count=4,
        snn_config=SNNConfig(hidden_size=16, num_steps=4),
        learning_rate=0.01,
        num_heads=3,
        trunk_lr_scale=0.1,
        seed=19,
    )
    legacy_ckpt = legacy_slow.save(tmp_path / "legacy_exp0012.pt")
    payload = torch.load(legacy_ckpt, map_location="cpu", weights_only=True)
    for key in (
        "post_phase0_trunk_lr_scale",
        "split_trunk_param_groups",
        "phase0_boundary_crossed",
        "active_trunk_lr_scale",
    ):
        payload.pop(key, None)
    torch.save(payload, legacy_ckpt)

    loaded_legacy = SNNQLearner.load(legacy_ckpt)
    assert loaded_legacy.trunk_lr_scale == 0.1
    assert loaded_legacy.post_phase0_trunk_lr_scale == 1.0
    assert loaded_legacy.split_trunk_param_groups is True
    assert loaded_legacy.phase0_boundary_crossed is False
    assert loaded_legacy._optimizer is not None
    assert len(loaded_legacy._optimizer.param_groups) == 2
    assert math.isclose(float(loaded_legacy._optimizer.param_groups[0]["lr"]), 0.001, rel_tol=1e-12)
