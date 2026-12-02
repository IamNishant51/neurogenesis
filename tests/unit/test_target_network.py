"""Unit tests for delayed hard-synced target Q stabilization (EXP-0010, P2-08)."""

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
    load_config,
)
from neurogenesis.learners import (
    LinearRateLearner,
    SNNQLearner,
    build_learner,
    count_learner_parameters,
)


def test_target_sync_steps_validation_and_legacy_config_hash(tmp_path: Path) -> None:
    assert LearnerConfig().target_sync_steps == 0

    for bad_val in (True, False, -1, -100):
        with pytest.raises(ValueError, match="target_sync_steps"):
            LearnerConfig(kind="linear_rate", target_sync_steps=bad_val)

    for non_td_kind in ("random", "tabular_q", "snn_fixed", "snn_stdp", "snn_rstdp"):
        kwargs: dict[str, object] = {"kind": non_td_kind, "target_sync_steps": 100}
        if non_td_kind == "snn_stdp":
            kwargs["plasticity"] = PlasticityConfig(rule="stdp", enabled=True)
        elif non_td_kind == "snn_rstdp":
            kwargs["plasticity"] = PlasticityConfig(rule="rstdp", enabled=True)
        with pytest.raises(ValueError, match="target_sync_steps > 0"):
            LearnerConfig(**kwargs)  # type: ignore[arg-type]

    # Legacy config hash preservation when target_sync_steps == 0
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
    assert "target_sync_steps" not in cfg_default.to_dict()["learner"]
    assert (
        cfg_default.config_hash()
        == "58eb1eebbf16fcf94a772f511523a2873ec06d18c4dd131dbf64356462b34a17"
    )

    cfg_snn_default = ExperimentConfig(learner=LearnerConfig(kind="snn_surrogate"))
    cfg_snn_zero = ExperimentConfig(
        learner=LearnerConfig(kind="snn_surrogate", target_sync_steps=0)
    )
    cfg_snn_100 = ExperimentConfig(
        learner=LearnerConfig(kind="snn_surrogate", target_sync_steps=100)
    )
    assert cfg_snn_default.config_hash() == cfg_snn_zero.config_hash()
    assert cfg_snn_zero.config_hash() != cfg_snn_100.config_hash()
    assert cfg_snn_100.to_dict()["learner"]["target_sync_steps"] == 100

    cfg_yaml = tmp_path / "target_sync.yaml"
    cfg_yaml.write_text(
        "schema_version: 1\n"
        "experiment_id: EXP-TARGET-YAML\n"
        "learner:\n"
        "  kind: linear_rate\n"
        "  learning_rate: 0.1\n"
        "  target_sync_steps: 100\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_yaml)
    assert loaded.learner.target_sync_steps == 100


def test_linear_rate_target_freeze_sync_cadence_and_bootstrap_isolation() -> None:
    obs = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    nxt = (0.25, 0.0, 1.0, 0.0, 0.0, 0.0)
    learner = build_learner(
        LearnerConfig(
            kind="linear_rate",
            learning_rate=0.1,
            discount=0.95,
            context=TaskContextConfig(mode="task_head", num_tasks=3),
            target_sync_steps=4,
        ),
        observation_dim=6,
        action_count=4,
        seed=11,
    )
    assert isinstance(learner, LinearRateLearner)
    assert count_learner_parameters(learner) == 84
    assert learner.target_shadow_parameter_count == 84
    assert learner._target_head_weights is not None

    initial_target = [[list(row) for row in head] for head in learner._target_head_weights]

    # Set distinct target vs live next-state values to verify bootstrap uses frozen target
    learner.set_task_context(1)
    q_cur = learner._q_values(learner._features(obs), task_index=1)[2]
    expected_next_max = max(
        learner._q_values(learner._features(nxt), task_index=1, use_target=True)
    )
    td_err = learner.observe(obs, 2, 1.0, nxt, False, task_index=1)
    assert math.isclose(td_err, abs((1.0 + 0.95 * expected_next_max) - q_cur), rel_tol=1e-12)

    # Updates 1..3 keep target weights frozen at initial snapshot
    learner.observe(obs, 1, -0.02, nxt, False, task_index=0)
    learner.observe(obs, 0, 0.5, nxt, False, task_index=2)
    assert learner._td_update_count == 3
    assert learner.target_sync_count == 0
    assert learner._target_head_weights == initial_target
    assert learner._head_weights != learner._target_head_weights

    # Update 4 triggers hard sync to live weights
    learner.observe(obs, 3, -0.02, nxt, False, task_index=1)
    assert learner._td_update_count == 4
    assert learner.target_sync_count == 1
    assert learner._target_head_weights == learner._head_weights


def test_snn_target_freeze_no_grad_mixed_replay_sync_and_bootstrap_isolation() -> None:
    obs = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    nxt = (0.25, 0.0, 1.0, 0.0, 0.0, 0.0)
    learner = build_learner(
        LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.05,
            discount=0.95,
            snn=SNNConfig(hidden_size=32, num_steps=8),
            context=TaskContextConfig(mode="task_head", num_tasks=3),
            target_sync_steps=4,
        ),
        observation_dim=6,
        action_count=4,
        seed=23,
    )
    assert isinstance(learner, SNNQLearner)
    assert count_learner_parameters(learner) == 620
    assert learner.target_shadow_parameter_count == 620
    assert learner._target_network is not None
    assert learner._optimizer is not None

    # No trainable params or optimizer tracking in _target_network
    target_param_ids = {id(p) for p in learner._target_network.parameters()}
    opt_param_ids = {id(p) for g in learner._optimizer.param_groups for p in g["params"]}
    assert target_param_ids.isdisjoint(opt_param_ids)
    assert all(not p.requires_grad for p in learner._target_network.parameters())

    initial_target_params = [p.detach().clone() for p in learner._target_network.parameters()]

    # Update 1: live weights diverge while _target_network stays frozen
    learner.set_task_context(0)
    learner.act(obs)
    assert learner._post_act_state is not None
    post_mem_before = learner._post_act_state[0].clone()
    learner.observe(obs, 1, 1.0, nxt, False)
    assert torch.equal(learner.network.lif.membrane_mv, post_mem_before)
    assert learner._td_update_count == 1
    assert learner.target_sync_count == 0
    for p_cur, p_init in zip(
        learner._target_network.parameters(), initial_target_params, strict=True
    ):
        assert torch.equal(p_cur, p_init)
        assert p_cur.grad is None

    # Update 2 (online): verify observe() bootstraps from frozen _target_network, not drifted live
    learner.act(obs)
    assert learner._last_forward is not None
    assert learner._post_act_state is not None
    q_cur_online = float(learner._last_forward.readout[2].item())
    with torch.no_grad():
        target_next = learner._target_network(
            torch.tensor(nxt, dtype=torch.float32),
            initial_state=learner._post_act_state,
            persist_state=False,
            task_index=0,
        )
        live_next = learner.network(
            torch.tensor(nxt, dtype=torch.float32),
            initial_state=learner._post_act_state,
            persist_state=False,
            task_index=0,
        )
        assert not torch.allclose(target_next.readout, live_next.readout)
        expected_target_max = float(target_next.readout.max().item())
        live_max = float(live_next.readout.max().item())
    td_online = learner.observe(obs, 2, 0.5, nxt, False)
    assert math.isclose(
        td_online, abs((0.5 + 0.95 * expected_target_max) - q_cur_online), abs_tol=1e-5
    )
    assert not math.isclose(td_online, abs((0.5 + 0.95 * live_max) - q_cur_online), abs_tol=1e-6)

    # Update 3 (replay): verify observe_replay() bootstraps from frozen _target_network
    with torch.no_grad():
        zero_state = learner._zero_lif_state()
        q_cur_replay = float(
            learner.network(
                torch.tensor(obs, dtype=torch.float32),
                initial_state=zero_state,
                persist_state=False,
                task_index=1,
            )
            .readout[2]
            .item()
        )
        replay_target_res = learner._target_network(
            torch.tensor(nxt, dtype=torch.float32),
            initial_state=zero_state,
            persist_state=False,
            task_index=1,
        )
        replay_live_res = learner.network(
            torch.tensor(nxt, dtype=torch.float32),
            initial_state=zero_state,
            persist_state=False,
            task_index=1,
        )
        assert not torch.allclose(replay_target_res.readout, replay_live_res.readout)
        replay_target_max = float(replay_target_res.readout.max().item())
        replay_live_max = float(replay_live_res.readout.max().item())

    td_replay = learner.observe_replay(obs, 2, 0.5, nxt, False, task_index=1)
    assert math.isclose(
        td_replay, abs((0.5 + 0.95 * replay_target_max) - q_cur_replay), abs_tol=1e-5
    )
    assert not math.isclose(
        td_replay, abs((0.5 + 0.95 * replay_live_max) - q_cur_replay), abs_tol=1e-6
    )
    assert learner._td_update_count == 3
    assert learner.target_sync_count == 0
    for p_cur, p_init in zip(
        learner._target_network.parameters(), initial_target_params, strict=True
    ):
        assert torch.equal(p_cur, p_init)
        assert p_cur.grad is None

    # Update 4 (replay) triggers hard sync across online + replay cadence
    learner.observe_replay(obs, 3, -0.02, nxt, False, task_index=2)
    assert learner._td_update_count == 4
    assert learner.target_sync_count == 1
    for p_target, p_live in zip(
        learner._target_network.parameters(), learner.network.parameters(), strict=True
    ):
        assert torch.equal(p_target, p_live)
        assert not p_target.requires_grad


def test_snn_checkpoint_compatibility_old_and_target_sync(tmp_path: Path) -> None:
    obs = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    nxt = (0.25, 0.0, 1.0, 0.0, 0.0, 0.0)

    # 1. New checkpoint with target_sync_steps > 0 preserves target weights and TD update count
    snn = SNNQLearner(
        observation_dim=6,
        action_count=4,
        snn_config=SNNConfig(hidden_size=16, num_steps=4),
        learning_rate=0.05,
        num_heads=3,
        target_sync_steps=5,
        seed=31,
    )
    snn.set_task_context(0)
    for _ in range(3):
        snn.act(obs)
        snn.observe(obs, 1, 0.5, nxt, False)
    assert snn._td_update_count == 3
    assert snn.target_sync_count == 0

    ckpt = snn.save(tmp_path / "target_ckpt.pt")
    restored = SNNQLearner.load(ckpt)
    assert restored.target_sync_steps == 5
    assert restored._td_update_count == 3
    assert restored.target_sync_count == 0
    assert restored._target_network is not None
    assert snn._target_network is not None
    assert all(not p.requires_grad for p in restored._target_network.parameters())
    for p_a, p_b in zip(
        snn._target_network.parameters(), restored._target_network.parameters(), strict=True
    ):
        assert torch.equal(p_a, p_b)

    # Continuing 2 more updates triggers sync at update 5 identically on both
    for step_idx in range(2):
        snn.observe_replay(obs, step_idx, -0.02, nxt, False, task_index=1)
        restored.observe_replay(obs, step_idx, -0.02, nxt, False, task_index=1)
    assert restored._td_update_count == snn._td_update_count == 5
    assert restored.target_sync_count == snn.target_sync_count == 1
    for p_a, p_b in zip(
        snn._target_network.parameters(), restored._target_network.parameters(), strict=True
    ):
        assert torch.equal(p_a, p_b)

    # 2. Legacy EXP-0001..EXP-0009 checkpoint (without EXP-0010 keys) loads cleanly
    legacy = SNNQLearner(
        observation_dim=6,
        action_count=4,
        snn_config=SNNConfig(hidden_size=16, num_steps=4),
        learning_rate=0.05,
        num_heads=3,
        seed=31,
    )
    legacy_ckpt = legacy.save(tmp_path / "legacy_ckpt.pt")
    payload = torch.load(legacy_ckpt, map_location="cpu", weights_only=True)
    for key in (
        "target_sync_steps",
        "td_update_count",
        "target_sync_count",
        "target_network_state_dict",
    ):
        payload.pop(key, None)
    torch.save(payload, legacy_ckpt)

    loaded_legacy = SNNQLearner.load(legacy_ckpt)
    assert loaded_legacy.target_sync_steps == 0
    assert loaded_legacy._td_update_count == 0
    assert loaded_legacy.target_sync_count == 0
    assert loaded_legacy._target_network is None
