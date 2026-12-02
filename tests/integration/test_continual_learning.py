"""Integration tests for multi-task sequence, forgetting/transfer metrics, and isolation (T042)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neurogenesis.config import LearnerConfig, MemoryConfig, SNNConfig
from neurogenesis.environments import GridWorld
from neurogenesis.experiments import (
    compute_continual_metrics,
    default_continual_tasks,
    derive_seed,
    run_continual_sequence,
)


def test_default_continual_tasks_have_distinct_layouts_and_shared_interface() -> None:
    tasks = default_continual_tasks()
    assert len(tasks) >= 3
    envs = [GridWorld(t.environment, split="train", seed=0) for t in tasks]
    assert len({e.observation_dim for e in envs}) == 1
    assert len({e.action_count for e in envs}) == 1
    assert len({t.environment.goal for t in tasks}) == len(tasks)


def test_compute_continual_metrics_matches_specification() -> None:
    tasks = default_continual_tasks()
    # Phases: 0 (init), 1 (after T0), 2 (after T1), 3 (after T2)
    return_matrix = [
        [-1.0, -1.0, -1.0],
        [0.8, -0.5, -0.8],
        [0.4, 0.7, -0.2],
        [0.2, 0.3, 0.6],
    ]
    completion_matrix = [
        [0.0, 0.0, 0.0],
        [1.0, 0.2, 0.0],
        [0.6, 1.0, 0.4],
        [0.4, 0.5, 1.0],
    ]
    scratch_returns = [0.8, 0.6, 0.9]
    metrics = compute_continual_metrics(return_matrix, completion_matrix, scratch_returns, tasks)

    # Forgetting: T0 peak (after phase 1..2) = 0.8 -> final 0.2 => 0.6
    #             T1 peak (after phase 2..2) = 0.7 -> final 0.3 => 0.4
    assert metrics["per_task_forgetting"]["task_a_southeast"] == 0.6
    assert metrics["per_task_forgetting"]["task_b_northeast"] == 0.4
    assert metrics["mean_forgetting"] == 0.5
    assert metrics["zero_shot_transfer"]["task_b_northeast"] == 0.5
    assert metrics["zero_shot_transfer"]["task_c_center_wall"] == 0.8
    assert metrics["transfer_vs_scratch"]["task_b_northeast"] == 0.1
    assert metrics["transfer_vs_scratch"]["task_c_center_wall"] == -0.3
    assert metrics["mean_transfer_vs_scratch"] == -0.1


def test_continual_sequence_isolation_and_determinism(tmp_path: Path) -> None:
    cfg = LearnerConfig(
        kind="snn_surrogate",
        learning_rate=0.01,
        discount=0.95,
        epsilon=0.1,
        snn=SNNConfig(hidden_size=16, num_steps=4),
        memory=MemoryConfig(
            capacity=150,
            eviction_policy="fifo",
            replay_policy="task_balanced",
            replay_steps=1,
        ),
    )
    run_a = run_continual_sequence(
        cfg,
        experiment_id="EXP-T042-TEST",
        seed=101,
        episodes_per_phase=4,
        eval_episodes=3,
        output_dir=tmp_path,
        run_id="seq-a",
    )
    run_b = run_continual_sequence(
        cfg,
        experiment_id="EXP-T042-TEST",
        seed=101,
        episodes_per_phase=4,
        eval_episodes=3,
        output_dir=tmp_path,
        run_id="seq-b",
    )

    assert len(run_a.return_matrix) == 4
    assert all(len(row) == 3 for row in run_a.return_matrix)
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.return_matrix == run_b.return_matrix
    assert run_a.completion_matrix == run_b.completion_matrix
    assert run_a.scratch_returns == run_b.scratch_returns
    assert run_a.mean_forgetting == run_b.mean_forgetting
    assert run_a.mean_transfer_vs_scratch == run_b.mean_transfer_vs_scratch
    assert run_a.memory_bytes_stored == run_b.memory_bytes_stored
    assert run_a.replay_steps == run_b.replay_steps > 0
    assert (run_a.artifact_dir / "continual_metrics.json").is_file()
    assert (run_a.artifact_dir / "return_matrix.csv").is_file()
    assert (run_a.artifact_dir / "checksums.sha256").is_file()

    # Held-out test seeds and train phase seeds never collide.
    train_seeds = {
        derive_seed(101, "train", f"continual_phase_{t.task_id}") for t in default_continual_tasks()
    }
    test_seeds = {
        derive_seed(101, "test", f"continual_env_{t.task_id}") for t in default_continual_tasks()
    }
    assert train_seeds.isdisjoint(test_seeds)
    metrics_json = json.loads(
        (run_a.artifact_dir / "continual_metrics.json").read_text(encoding="utf-8")
    )
    assert metrics_json["memory_stats"]["count"] <= 150


def test_continual_replay_interval_scaling_and_legacy_parity(tmp_path: Path) -> None:
    tasks = default_continual_tasks()

    def _run(interval: int | None, run_id: str) -> Any:
        mem = (
            MemoryConfig(
                capacity=120,
                eviction_policy="per_task_fifo",
                replay_policy="task_balanced",
                replay_steps=1,
            )
            if interval is None
            else MemoryConfig(
                capacity=120,
                eviction_policy="per_task_fifo",
                replay_policy="task_balanced",
                replay_steps=1,
                replay_interval=interval,
            )
        )
        cfg = LearnerConfig(
            kind="linear_rate",
            learning_rate=0.1,
            discount=0.95,
            epsilon=0.1,
            memory=mem,
        )
        return run_continual_sequence(
            cfg,
            experiment_id="EXP-CONTINUAL-INTERVAL",
            seed=101,
            episodes_per_phase=3,
            eval_episodes=2,
            tasks=tasks,
            output_dir=tmp_path,
            run_id=run_id,
        )

    run_default = _run(None, "default")
    run_i1 = _run(1, "interval-1")
    run_i10 = _run(10, "interval-10")

    assert run_default.transition_digest == run_i1.transition_digest
    assert run_default.return_matrix == run_i1.return_matrix
    assert run_default.replay_steps == run_i1.replay_steps == run_i1.total_env_steps
    assert run_i10.replay_steps == run_i10.total_env_steps // 10
    assert 0 < run_i10.replay_steps < run_i1.replay_steps
