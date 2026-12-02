"""Unit tests for Phase 2 TaskContextConfig, routing, isolation, replay, and compatibility."""

from __future__ import annotations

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
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence
from neurogenesis.experiments.runner import _apply_replay_transition
from neurogenesis.learners import (
    LinearRateLearner,
    SNNQLearner,
    augment_observation_with_task,
    build_learner,
    count_learner_parameters,
    encode_task_onehot,
)
from neurogenesis.memory import EpisodicMemory, MemoryRecord


def test_task_context_config_validation_and_yaml_load(tmp_path: Path) -> None:
    default_cfg = TaskContextConfig()
    assert default_cfg.mode == "none"
    assert default_cfg.num_tasks == 3

    with pytest.raises(ValueError, match="Unsupported task context mode"):
        TaskContextConfig(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_tasks"):
        TaskContextConfig(num_tasks=0)
    with pytest.raises(ValueError, match="num_tasks"):
        TaskContextConfig(num_tasks=True)
    with pytest.raises(ValueError, match="random policy"):
        LearnerConfig(kind="random", context=TaskContextConfig(mode="onehot_input"))
    with pytest.raises(ValueError, match="tabular_q"):
        LearnerConfig(kind="tabular_q", context=TaskContextConfig(mode="task_head"))
    with pytest.raises(ValueError, match="local plasticity"):
        LearnerConfig(
            kind="snn_rstdp",
            plasticity=PlasticityConfig(rule="rstdp", enabled=True),
            context=TaskContextConfig(mode="task_head"),
        )

    cfg_path = tmp_path / "ctx.yaml"
    cfg_path.write_text(
        "schema_version: 1\n"
        "experiment_id: EXP-CTX-UNIT\n"
        "learner:\n"
        "  kind: snn_surrogate\n"
        "  context:\n"
        "    mode: task_head\n"
        "    num_tasks: 3\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_path)
    assert loaded.learner.context == TaskContextConfig(mode="task_head", num_tasks=3)


def test_mode_none_preserves_config_hash_and_continual_behavior(tmp_path: Path) -> None:
    base = ExperimentConfig(learner=LearnerConfig(kind="snn_surrogate", snn=SNNConfig()))
    explicit_none = ExperimentConfig(
        learner=LearnerConfig(
            kind="snn_surrogate",
            snn=SNNConfig(),
            context=TaskContextConfig(mode="none", num_tasks=3),
        )
    )
    assert base.to_dict() == explicit_none.to_dict()
    assert "context" not in explicit_none.to_dict()["learner"]
    assert base.config_hash() == explicit_none.config_hash()

    smoke_hash = load_config(Path("configs/experiments/smoke.yaml")).config_hash()
    assert len(smoke_hash) == 64

    tasks = default_continual_tasks()
    run_a = run_continual_sequence(
        LearnerConfig(kind="linear_rate", learning_rate=0.1, epsilon=0.1),
        experiment_id="CTX-NONE-A",
        seed=101,
        episodes_per_phase=3,
        eval_episodes=2,
        tasks=tasks,
        output_dir=tmp_path,
        run_id="none-a",
    )
    run_b = run_continual_sequence(
        LearnerConfig(
            kind="linear_rate",
            learning_rate=0.1,
            epsilon=0.1,
            context=TaskContextConfig(mode="none", num_tasks=3),
        ),
        experiment_id="CTX-NONE-B",
        seed=101,
        episodes_per_phase=3,
        eval_episodes=2,
        tasks=tasks,
        output_dir=tmp_path,
        run_id="none-b",
    )
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.return_matrix == run_b.return_matrix
    assert run_a.completion_matrix == run_b.completion_matrix
    assert run_a.parameter_count == run_b.parameter_count == 28


def test_context_encoding_shape_and_task_head_isolation(tmp_path: Path) -> None:
    assert encode_task_onehot(1, 3) == (0.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="outside"):
        encode_task_onehot(3, 3)

    obs = (0.25, 0.5, 1.0, 0.0, 0.0, 1.0)
    aug = augment_observation_with_task(obs, TaskContextConfig(mode="onehot_input", num_tasks=3), 2)
    assert len(aug) == 9
    assert aug == (*obs, 0.0, 0.0, 1.0)

    # LinearRateLearner head isolation across tasks
    lin = build_learner(
        LearnerConfig(
            kind="linear_rate",
            learning_rate=0.1,
            context=TaskContextConfig(mode="task_head", num_tasks=3),
        ),
        observation_dim=6,
        action_count=4,
        seed=7,
    )
    assert isinstance(lin, LinearRateLearner)
    assert count_learner_parameters(lin) == 84
    head0_before = [list(row) for row in lin._head_weights[0]]
    head2_before = [list(row) for row in lin._head_weights[2]]
    lin.set_task_context(1)
    lin.observe(obs, 2, 1.0, obs, True)
    assert lin._head_weights[0] == head0_before
    assert lin._head_weights[2] == head2_before
    assert lin._head_weights[1][2] != [0.0] * 7

    # SNNQLearner head isolation and save/load round-trip
    snn = build_learner(
        LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            snn=SNNConfig(hidden_size=16, num_steps=16),
            context=TaskContextConfig(mode="task_head", num_tasks=3),
        ),
        observation_dim=6,
        action_count=4,
        seed=13,
    )
    assert isinstance(snn, SNNQLearner)
    head0_w_before = snn.network.fc_out.weight.detach().clone()
    extra1 = snn.network.extra_heads[1]
    assert isinstance(extra1, torch.nn.Linear)
    head2_w_before = extra1.weight.detach().clone()

    # Train Task 0 once (populating Adam state), then verify Task 1 leaves Task 0 head untouched
    snn.set_task_context(0)
    snn.act(obs)
    snn.observe(obs, 1, 1.0, obs, True)
    head0_after_t0_w = snn.network.fc_out.weight.detach().clone()
    head0_after_t0_b = snn.network.fc_out.bias.detach().clone()
    assert not torch.equal(head0_after_t0_w, head0_w_before)

    snn.set_task_context(1)
    snn.act(obs)
    snn.observe(obs, 0, -0.02, obs, False)
    assert torch.equal(snn.network.fc_out.weight, head0_after_t0_w)
    assert torch.equal(snn.network.fc_out.bias, head0_after_t0_b)
    assert torch.equal(extra1.weight, head2_w_before)

    ckpt = snn.save(tmp_path / "snn_multihead.pt")
    restored = SNNQLearner.load(ckpt)
    assert restored.num_heads == 3
    assert count_learner_parameters(restored) == count_learner_parameters(snn)
    assert torch.equal(restored.network.fc_out.weight, snn.network.fc_out.weight)


def test_replay_routing_uses_record_task_id_and_enforces_train_split() -> None:
    obs = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    nxt = (0.25, 0.0, 1.0, 0.0, 0.0, 0.0)
    ctx_head = TaskContextConfig(mode="task_head", num_tasks=3)
    snn = build_learner(
        LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.05,
            snn=SNNConfig(hidden_size=16, num_steps=16),
            context=ctx_head,
        ),
        observation_dim=6,
        action_count=4,
        seed=5,
    )
    assert isinstance(snn, SNNQLearner)
    snn.set_task_context(2)
    head0_before = snn.network.fc_out.weight.detach().clone()
    extra1 = snn.network.extra_heads[1]
    assert isinstance(extra1, torch.nn.Linear)
    head2_before = extra1.weight.detach().clone()

    rec_t0 = MemoryRecord(
        task_id="task_a",
        env_version="gridworld-v1",
        split="train",
        seed=101,
        step_index=0,
        observation=obs,
        action=1,
        reward=1.0,
        next_observation=nxt,
        terminated=True,
    )
    _apply_replay_transition(snn, rec_t0, context=ctx_head, task_index=0)
    assert snn._active_task_index == 2  # online active task untouched by replay
    assert not torch.equal(snn.network.fc_out.weight, head0_before)
    assert torch.equal(extra1.weight, head2_before)

    # onehot_input replay routes distinct tabular Q keys using record.task_id
    ctx_onehot = TaskContextConfig(mode="onehot_input", num_tasks=3)
    tab = build_learner(
        LearnerConfig(kind="tabular_q", context=ctx_onehot),
        observation_dim=9,
        action_count=4,
        seed=5,
    )
    _apply_replay_transition(tab, rec_t0, context=ctx_onehot, task_index=0)
    expected_key = (*obs, 1.0, 0.0, 0.0)
    assert expected_key in tab._q_table  # type: ignore[attr-defined]
    assert (*obs, 0.0, 1.0, 0.0) not in tab._q_table  # type: ignore[attr-defined]

    # EpisodicMemory still strictly rejects non-train splits
    mem = EpisodicMemory(MemoryConfig(capacity=16), seed=1)
    with pytest.raises(ValueError, match="split='train' only"):
        mem.append(
            MemoryRecord(
                task_id="task_a",
                env_version="gridworld-v1",
                split="test",
                seed=101,
                step_index=0,
                observation=obs,
                action=0,
                reward=0.0,
                next_observation=nxt,
                terminated=False,
            )
        )
