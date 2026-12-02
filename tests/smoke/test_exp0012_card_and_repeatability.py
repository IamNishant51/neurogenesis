"""Smoke tests for EXP-0012 card, group wiring, and slow-trunk Task-IL repeatability."""

from __future__ import annotations

from pathlib import Path

import yaml

from neurogenesis.config import LearnerConfig, MemoryConfig, SNNConfig, TaskContextConfig
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence


def test_exp0012_card_and_group_wiring() -> None:
    card_path = Path("experiments/cards/EXP-0012-phase2-snn-trunk-stabilization.yaml")
    report_path = Path("experiments/reports/EXP-0012-phase2-snn-trunk-stabilization.md")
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
    assert card["id"] == "EXP-0012"
    assert card["status"] in ("approved", "complete")
    if card["status"] == "complete":
        assert report_path.is_file()
    assert len(card["seeds"]) == 5

    from experiments.run_exp0012 import ORDERED_GROUPS, _build_condition_groups

    groups, ctrl = _build_condition_groups(card)
    assert ctrl["trunk_lr_scale_values"] == [1.0, 0.1]
    assert ctrl["replay_interval_values"] == [1, 10]
    for grp in ("snn_task_head_ctrl", "snn_task_head_trunk_slow", "snn_auxiliary_ablation"):
        assert len(groups[grp]) <= 3

    built_names = [name for grp in ORDERED_GROUPS for name, _ in groups[grp]]
    card_names = [
        name
        for block in card["independent_variables"]
        for names in block.values()
        for name in names
    ]
    assert len(built_names) == len(card_names) == 13
    assert built_names == card_names


def test_exp0012_seed101_slow_trunk_repeatability(tmp_path: Path) -> None:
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
            "snn_task_head_slow",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=SNNConfig(hidden_size=16, num_steps=4),
                context=TaskContextConfig(mode="task_head", num_tasks=3),
                memory=fifo_i10,
                target_sync_steps=0,
                trunk_lr_scale=0.1,
            ),
        ),
        (
            "snn_onehot_slow",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=SNNConfig(hidden_size=16, num_steps=4),
                context=TaskContextConfig(mode="onehot_input", num_tasks=3),
                memory=fifo_i10,
                target_sync_steps=0,
                trunk_lr_scale=0.1,
            ),
        ),
    ]
    for label, cfg in configs:
        run_a = run_continual_sequence(
            cfg,
            experiment_id=f"EXP-0012-SMOKE-{label.upper()}",
            seed=101,
            episodes_per_phase=3,
            eval_episodes=2,
            tasks=tasks,
            output_dir=tmp_path,
            run_id="repeat-a",
        )
        run_b = run_continual_sequence(
            cfg,
            experiment_id=f"EXP-0012-SMOKE-{label.upper()}",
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
        assert run_a.replay_steps == run_b.replay_steps == run_a.total_env_steps // 10
        assert run_a.replay_steps > 0
