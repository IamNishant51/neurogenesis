"""Smoke tests for EXP-0011 card, group wiring, and replay_interval Task-IL repeatability."""

from __future__ import annotations

from pathlib import Path

import yaml

from neurogenesis.config import LearnerConfig, MemoryConfig, SNNConfig, TaskContextConfig
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence


def test_exp0011_card_and_group_wiring() -> None:
    card_path = Path("experiments/cards/EXP-0011-phase2-replay-cadence-isolation.yaml")
    report_path = Path("experiments/reports/EXP-0011-phase2-replay-cadence-isolation.md")
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    for key in (
        "id",
        "status",
        "owner_approval",
        "question",
        "hypothesis",
        "baselines",
        "primary_metrics",
        "seeds",
        "success_vs_failure_criteria",
        "analysis_plan",
    ):
        assert key in card
    assert card["id"] == "EXP-0011"
    assert card["status"] in ("approved", "complete")
    if card["status"] == "complete":
        assert report_path.is_file()
    assert len(card["seeds"]) == 5
    assert "linear_rate_task_head_replay_per_task_fifo_target_sync_interval1" in card["baselines"]

    from experiments.run_exp0011 import ORDERED_GROUPS, _build_condition_groups

    groups, ctrl = _build_condition_groups(card)
    assert int(ctrl["replay_interval_when_enabled"]) == 10
    for grp in ("snn_task_head_ctrl", "snn_task_head_interval10", "snn_onehot_interval10"):
        assert len(groups[grp]) <= 3

    built_names = [name for grp in ORDERED_GROUPS for name, _ in groups[grp]]
    card_names = [
        name
        for block in card["independent_variables"]
        for names in block.values()
        for name in names
    ]
    assert len(built_names) == len(card_names) == 18
    assert built_names == card_names


def test_exp0011_seed101_replay_interval_repeatability(tmp_path: Path) -> None:
    tasks = default_continual_tasks()
    fifo_i10 = MemoryConfig(
        capacity=120,
        eviction_policy="per_task_fifo",
        replay_policy="task_balanced",
        replay_steps=1,
        replay_interval=10,
    )
    configs: list[tuple[str, LearnerConfig]] = [
        (
            "linear_task_head",
            LearnerConfig(
                kind="linear_rate",
                learning_rate=0.1,
                discount=0.95,
                epsilon=0.1,
                context=TaskContextConfig(mode="task_head", num_tasks=3),
                memory=fifo_i10,
                target_sync_steps=100,
            ),
        ),
        (
            "snn_task_head",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=SNNConfig(hidden_size=16, num_steps=4),
                context=TaskContextConfig(mode="task_head", num_tasks=3),
                memory=fifo_i10,
                target_sync_steps=100,
            ),
        ),
        (
            "snn_onehot",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=SNNConfig(hidden_size=16, num_steps=4),
                context=TaskContextConfig(mode="onehot_input", num_tasks=3),
                memory=fifo_i10,
                target_sync_steps=100,
            ),
        ),
    ]
    for label, cfg in configs:
        run_a = run_continual_sequence(
            cfg,
            experiment_id=f"EXP-0011-SMOKE-{label.upper()}",
            seed=101,
            episodes_per_phase=3,
            eval_episodes=2,
            tasks=tasks,
            output_dir=tmp_path,
            run_id="repeat-a",
        )
        run_b = run_continual_sequence(
            cfg,
            experiment_id=f"EXP-0011-SMOKE-{label.upper()}",
            seed=101,
            episodes_per_phase=3,
            eval_episodes=2,
            tasks=tasks,
            output_dir=tmp_path,
            run_id="repeat-b",
        )
        assert run_a.transition_digest == run_b.transition_digest
        assert run_a.return_matrix == run_b.return_matrix
        assert run_a.mean_forgetting == run_b.mean_forgetting
        assert run_a.memory_bytes_stored == run_b.memory_bytes_stored
        assert run_a.parameter_count == run_b.parameter_count > 0
        assert run_a.target_shadow_parameter_count == run_a.parameter_count
        assert run_a.target_sync_count == run_b.target_sync_count > 0
        assert run_a.replay_steps == run_b.replay_steps == run_a.total_env_steps // 10
        assert run_a.replay_steps > 0
