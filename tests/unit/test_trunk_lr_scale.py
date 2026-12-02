"""Unit tests for LearnerConfig.trunk_lr_scale validation, Adam groups, and checkpoints."""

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
from neurogenesis.learners import SNNQLearner, build_learner


def test_trunk_lr_scale_validation_and_legacy_config_hash() -> None:
    assert LearnerConfig().trunk_lr_scale == 1.0

    for bad_val in (True, False, 0.0, -0.1, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="trunk_lr_scale"):
            LearnerConfig(kind="snn_surrogate", trunk_lr_scale=bad_val)

    for non_surrogate_kind in (
        "random",
        "tabular_q",
        "linear_rate",
        "snn_fixed",
        "snn_stdp",
        "snn_rstdp",
    ):
        kwargs: dict[str, object] = {"kind": non_surrogate_kind, "trunk_lr_scale": 0.1}
        if non_surrogate_kind == "snn_stdp":
            kwargs["plasticity"] = PlasticityConfig(rule="stdp", enabled=True)
        elif non_surrogate_kind == "snn_rstdp":
            kwargs["plasticity"] = PlasticityConfig(rule="rstdp", enabled=True)
        with pytest.raises(ValueError, match="trunk_lr_scale != 1.0"):
            LearnerConfig(**kwargs)  # type: ignore[arg-type]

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
    assert "trunk_lr_scale" not in cfg_default.to_dict()["learner"]
    assert (
        cfg_default.config_hash()
        == "58eb1eebbf16fcf94a772f511523a2873ec06d18c4dd131dbf64356462b34a17"
    )

    cfg_snn_1 = ExperimentConfig(learner=LearnerConfig(kind="snn_surrogate", trunk_lr_scale=1.0))
    cfg_snn_01 = ExperimentConfig(learner=LearnerConfig(kind="snn_surrogate", trunk_lr_scale=0.1))
    assert "trunk_lr_scale" not in cfg_snn_1.to_dict()["learner"]
    assert cfg_snn_01.to_dict()["learner"]["trunk_lr_scale"] == 0.1
    assert cfg_snn_1.config_hash() != cfg_snn_01.config_hash()


def test_snn_adam_param_groups_and_inactive_head_isolation() -> None:
    legacy = build_learner(
        LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            snn=SNNConfig(hidden_size=32, num_steps=8),
            context=TaskContextConfig(mode="task_head", num_tasks=3),
            trunk_lr_scale=1.0,
        ),
        observation_dim=6,
        action_count=4,
        seed=23,
    )
    assert isinstance(legacy, SNNQLearner)
    assert legacy._optimizer is not None
    assert len(legacy._optimizer.param_groups) == 1
    assert math.isclose(float(legacy._optimizer.param_groups[0]["lr"]), 0.01, rel_tol=1e-12)

    slow = build_learner(
        LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            snn=SNNConfig(hidden_size=32, num_steps=8),
            context=TaskContextConfig(mode="task_head", num_tasks=3),
            trunk_lr_scale=0.1,
        ),
        observation_dim=6,
        action_count=4,
        seed=23,
    )
    assert isinstance(slow, SNNQLearner)
    assert slow._optimizer is not None
    assert len(slow._optimizer.param_groups) == 2

    fc_in_group, heads_group = slow._optimizer.param_groups
    assert math.isclose(float(fc_in_group["lr"]), 0.001, rel_tol=1e-12)
    assert math.isclose(float(heads_group["lr"]), 0.01, rel_tol=1e-12)
    assert [id(p) for p in fc_in_group["params"]] == [
        id(p) for p in slow.network.fc_in.parameters()
    ]
    assert [id(p) for p in heads_group["params"]] == [
        id(p) for p in [*slow.network.fc_out.parameters(), *slow.network.extra_heads.parameters()]
    ]

    # Task 0 TD step updates active head, scales fc_in step, and leaves extra_heads untouched.
    fc_in_before = slow.network.fc_in.weight.detach().clone()
    fc_in_full_before = legacy.network.fc_in.weight.detach().clone()
    fc_out_before = slow.network.fc_out.weight.detach().clone()
    fc_out_full_before = legacy.network.fc_out.weight.detach().clone()
    extra_heads = [h for h in slow.network.extra_heads if isinstance(h, torch.nn.Linear)]
    assert len(extra_heads) == 2
    inactive_before = [h.weight.detach().clone() for h in extra_heads]

    obs = (1.0, 0.5, 1.0, 0.25, 0.5, 1.0)
    nxt = (0.25, 0.0, 1.0, 0.0, 0.0, 0.0)
    legacy.set_task_context(0)
    slow.set_task_context(0)
    legacy.act(obs)
    slow.act(obs)
    legacy.observe(obs, 1, 1.0, nxt, False)
    slow.observe(obs, 1, 1.0, nxt, False)

    assert torch.allclose(slow.network.fc_out.weight, legacy.network.fc_out.weight, atol=1e-7)
    assert torch.allclose(slow.network.fc_out.bias, legacy.network.fc_out.bias, atol=1e-7)
    assert not torch.allclose(slow.network.fc_out.weight, fc_out_before)
    assert not torch.allclose(legacy.network.fc_out.weight, fc_out_full_before)
    fc_in_delta_slow = (slow.network.fc_in.weight - fc_in_before).abs().max().item()
    fc_in_delta_full = (legacy.network.fc_in.weight - fc_in_full_before).abs().max().item()
    assert fc_in_delta_full > 0.0
    assert math.isclose(fc_in_delta_slow, 0.1 * fc_in_delta_full, rel_tol=1e-4)

    for head, w_prev in zip(extra_heads, inactive_before, strict=True):
        assert head.weight.grad is None or torch.equal(
            head.weight.grad, torch.zeros_like(head.weight)
        )
        assert torch.equal(head.weight, w_prev)


def test_snn_trunk_lr_scale_checkpoint_roundtrip_and_legacy_load(tmp_path: Path) -> None:
    obs = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    nxt = (0.25, 0.0, 1.0, 0.0, 0.0, 0.0)
    learner = SNNQLearner(
        observation_dim=6,
        action_count=4,
        snn_config=SNNConfig(hidden_size=16, num_steps=4),
        learning_rate=0.01,
        num_heads=3,
        trunk_lr_scale=0.1,
        seed=19,
    )
    learner.set_task_context(1)
    learner.act(obs)
    learner.observe(obs, 2, 0.5, nxt, False)

    ckpt = learner.save(tmp_path / "slow_trunk.pt")
    restored = SNNQLearner.load(ckpt)
    assert restored.trunk_lr_scale == 0.1
    assert restored._optimizer is not None
    assert len(restored._optimizer.param_groups) == 2
    assert math.isclose(float(restored._optimizer.param_groups[0]["lr"]), 0.001, rel_tol=1e-12)
    assert math.isclose(float(restored._optimizer.param_groups[1]["lr"]), 0.01, rel_tol=1e-12)

    # Continuing TD step must produce identical weights on original and restored learners
    learner.observe_replay(obs, 1, -0.02, nxt, False, task_index=0)
    restored.observe_replay(obs, 1, -0.02, nxt, False, task_index=0)
    for p_a, p_b in zip(learner.network.parameters(), restored.network.parameters(), strict=True):
        assert torch.equal(p_a, p_b)

    # Legacy checkpoint without trunk_lr_scale defaults cleanly to 1.0 single-group Adam
    legacy = SNNQLearner(
        observation_dim=6,
        action_count=4,
        snn_config=SNNConfig(hidden_size=16, num_steps=4),
        learning_rate=0.01,
        num_heads=3,
        seed=19,
    )
    legacy_ckpt = legacy.save(tmp_path / "legacy_v1.pt")
    payload = torch.load(legacy_ckpt, map_location="cpu", weights_only=True)
    payload.pop("trunk_lr_scale", None)
    torch.save(payload, legacy_ckpt)

    loaded_legacy = SNNQLearner.load(legacy_ckpt)
    assert loaded_legacy.trunk_lr_scale == 1.0
    assert loaded_legacy._optimizer is not None
    assert len(loaded_legacy._optimizer.param_groups) == 1
    assert math.isclose(float(loaded_legacy._optimizer.param_groups[0]["lr"]), 0.01, rel_tol=1e-12)
