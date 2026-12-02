"""Unit tests for deterministic replay sampling and split isolation (T041)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neurogenesis.config import (
    ExperimentConfig,
    LearnerConfig,
    MemoryConfig,
    SNNConfig,
    load_config,
)
from neurogenesis.experiments import run_experiment
from neurogenesis.learners import SNNQLearner
from neurogenesis.memory import (
    SUPPORTED_ENV_VERSION,
    EpisodicMemory,
    MemoryRecord,
    ReplaySampler,
)


def _rec(task_id: str, step_index: int) -> MemoryRecord:
    return MemoryRecord(
        task_id=task_id,
        env_version=SUPPORTED_ENV_VERSION,
        split="train",
        seed=1,
        step_index=step_index,
        observation=(float(step_index), 0.1, 0.0, 0.0, 0.0, 0.0),
        action=step_index % 4,
        reward=1.0 if step_index % 5 == 0 else -0.02,
        next_observation=(float(step_index + 1), 0.1, 0.0, 0.0, 0.0, 0.0),
        terminated=(step_index % 5 == 0),
        checkpoint_ref="ep:0",
    )


def test_same_seed_and_memory_produce_identical_replay_sequence() -> None:
    mem = EpisodicMemory(MemoryConfig(capacity=32, eviction_policy="fifo"), seed=9)
    for i in range(18):
        mem.append(_rec("task-a" if i < 12 else "task-b", i))

    for policy in ("uniform", "task_balanced"):
        sampler_1 = ReplaySampler(policy=policy, seed=1234)
        sampler_2 = ReplaySampler(policy=policy, seed=1234)
        sampler_other = ReplaySampler(policy=policy, seed=9999)

        seq_1 = sampler_1.sample(mem, 16)
        seq_2 = sampler_2.sample(mem, 16)
        seq_other = sampler_other.sample(mem, 16)

        assert seq_1 == seq_2
        assert len(seq_1) == 16
        assert seq_1 != seq_other


def test_task_balanced_replay_covers_underrepresented_tasks() -> None:
    mem = EpisodicMemory(MemoryConfig(capacity=64, eviction_policy="fifo"), seed=3)
    for i in range(40):
        mem.append(_rec("majority-task", i))
    mem.append(_rec("rare-task", 100))

    sampler = ReplaySampler(policy="task_balanced", seed=77)
    batch = sampler.sample(mem, 40)
    rare_count = sum(1 for rec in batch if rec.task_id == "rare-task")
    assert 8 <= rare_count <= 32


def test_replay_sampler_and_runner_enforce_split_isolation(tmp_path: Path) -> None:
    mem = EpisodicMemory(MemoryConfig(capacity=16, eviction_policy="fifo"))
    rec = _rec("task-a", 0)
    object.__setattr__(rec, "split", "test")
    mem._records.append(rec)

    sampler = ReplaySampler(policy="uniform", seed=0)
    with pytest.raises(ValueError, match="split-isolation"):
        sampler.sample(mem, 4)

    test_cfg = ExperimentConfig(
        experiment_id="EXP-REPLAY-ISOLATION",
        seed=11,
        split="test",
        episodes=4,
        output_dir=str(tmp_path),
        learner=LearnerConfig(
            kind="tabular_q",
            memory=MemoryConfig(
                capacity=50,
                eviction_policy="fifo",
                replay_policy="uniform",
                replay_steps=4,
            ),
        ),
    )
    summary = run_experiment(test_cfg, run_id="heldout-test-run")
    metrics = json.loads((summary.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    assert summary.memory_count == 0
    assert summary.replay_steps == 0
    assert metrics["memory_stats"]["enabled"] is False
    assert metrics["memory_stats"]["total_replay_steps"] == 0


def test_snn_observe_replay_preserves_live_lif_state_and_repeats_deterministically(
    tmp_path: Path,
) -> None:
    learner = SNNQLearner(
        observation_dim=6,
        action_count=4,
        snn_config=SNNConfig(hidden_size=16, num_steps=4),
        trainable=True,
        seed=5,
    )
    learner.act((0.25, 0.25, 0.0, 0.0, 0.0, 0.0))
    live_v_before = learner.network.lif.membrane_mv.clone()
    td_replay = learner.observe_replay(
        (0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
        1,
        1.0,
        (1.0, 1.0, 0.0, 1.0, 1.0, 0.0),
        True,
    )
    assert td_replay > 0.0
    assert (learner.network.lif.membrane_mv == live_v_before).all()

    cfg = ExperimentConfig(
        experiment_id="EXP-REPLAY-REPEAT",
        seed=21,
        split="train",
        episodes=6,
        output_dir=str(tmp_path),
        learner=LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            snn=SNNConfig(hidden_size=16, num_steps=4),
            memory=MemoryConfig(
                capacity=100,
                eviction_policy="fifo",
                replay_policy="uniform",
                replay_steps=2,
            ),
        ),
    )
    run_a = run_experiment(cfg, run_id="replay-a")
    run_b = run_experiment(cfg, run_id="replay-b")
    assert run_a.replay_steps == run_b.replay_steps > 0
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.spike_train_digest == run_b.spike_train_digest
    assert run_a.mean_return == run_b.mean_return


def test_replay_interval_validation_and_legacy_config_hash(tmp_path: Path) -> None:
    assert MemoryConfig().replay_interval == 1

    for bad_val in (True, False, 0, -1, -10):
        with pytest.raises(ValueError, match="replay_interval"):
            MemoryConfig(replay_interval=bad_val)

    cfg_legacy = ExperimentConfig(
        experiment_id="HASH-CHECK",
        seed=42,
        learner=LearnerConfig(
            kind="tabular_q",
            memory=MemoryConfig(
                capacity=450, eviction_policy="fifo", replay_policy="task_balanced"
            ),
        ),
    )
    assert "replay_interval" not in cfg_legacy.to_dict()["learner"]["memory"]
    assert (
        cfg_legacy.config_hash()
        == "58eb1eebbf16fcf94a772f511523a2873ec06d18c4dd131dbf64356462b34a17"
    )

    cfg_default = ExperimentConfig(learner=LearnerConfig(memory=MemoryConfig(replay_steps=1)))
    cfg_interval_1 = ExperimentConfig(
        learner=LearnerConfig(memory=MemoryConfig(replay_steps=1, replay_interval=1))
    )
    cfg_interval_10 = ExperimentConfig(
        learner=LearnerConfig(memory=MemoryConfig(replay_steps=1, replay_interval=10))
    )
    assert cfg_default.config_hash() == cfg_interval_1.config_hash()
    assert cfg_interval_1.config_hash() != cfg_interval_10.config_hash()
    assert cfg_interval_10.to_dict()["learner"]["memory"]["replay_interval"] == 10

    cfg_yaml = tmp_path / "replay_interval.yaml"
    cfg_yaml.write_text(
        "schema_version: 1\n"
        "experiment_id: EXP-REPLAY-INTERVAL-YAML\n"
        "learner:\n"
        "  kind: linear_rate\n"
        "  learning_rate: 0.1\n"
        "  memory:\n"
        "    capacity: 120\n"
        "    eviction_policy: per_task_fifo\n"
        "    replay_policy: task_balanced\n"
        "    replay_steps: 1\n"
        "    replay_interval: 10\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_yaml)
    assert loaded.learner.memory is not None
    assert loaded.learner.memory.replay_interval == 10


def test_replay_interval_gating_exact_count_and_split_train(tmp_path: Path) -> None:
    def _cfg(split: str, interval: int) -> ExperimentConfig:
        return ExperimentConfig(
            experiment_id="EXP-REPLAY-GATE",
            seed=17,
            split=split,  # type: ignore[arg-type]
            episodes=5,
            output_dir=str(tmp_path),
            learner=LearnerConfig(
                kind="linear_rate",
                learning_rate=0.1,
                memory=MemoryConfig(
                    capacity=200,
                    eviction_policy="fifo",
                    replay_policy="uniform",
                    replay_steps=1,
                    replay_interval=interval,
                ),
            ),
        )

    run_i1 = run_experiment(_cfg("train", 1), run_id="interval-1")
    run_i10 = run_experiment(_cfg("train", 10), run_id="interval-10")
    run_test_i10 = run_experiment(_cfg("test", 10), run_id="split-test-i10")

    metrics_i1 = json.loads((run_i1.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics_i10 = json.loads((run_i10.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    assert run_i1.replay_steps == int(metrics_i1["total_steps"]) > 0
    assert run_i10.replay_steps == int(metrics_i10["total_steps"]) // 10
    assert 0 < run_i10.replay_steps < run_i1.replay_steps
    assert run_test_i10.memory_count == 0
    assert run_test_i10.replay_steps == 0
