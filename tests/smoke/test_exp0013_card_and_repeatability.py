"""Smoke tests for EXP-0013 card, group wiring, and post-Phase-0 consolidation repeatability."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from neurogenesis.config import LearnerConfig, MemoryConfig, SNNConfig, TaskContextConfig
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence
from neurogenesis.memory import EpisodicMemory, MemoryRecord


def test_exp0013_card_and_group_wiring() -> None:
    card_path = Path("experiments/cards/EXP-0013-phase2-trunk-consolidation-and-coverage.yaml")
    report_path = Path("experiments/reports/EXP-0013-phase2-trunk-consolidation-and-coverage.md")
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
    assert card["id"] == "EXP-0013"
    assert card["status"] in ("approved", "complete")
    if card["status"] == "complete":
        assert report_path.is_file()
    assert len(card["seeds"]) == 5

    from experiments.run_exp0013 import ORDERED_GROUPS, _build_condition_groups

    groups, ctrl = _build_condition_groups(card)
    assert ctrl["trunk_schedule_values"] == {
        "unconsolidated": {"trunk_lr_scale": 1.0, "post_phase0_trunk_lr_scale": 1.0},
        "step0_slow": {"trunk_lr_scale": 0.1, "post_phase0_trunk_lr_scale": 1.0},
        "post_phase0_slow": {"trunk_lr_scale": 1.0, "post_phase0_trunk_lr_scale": 0.1},
    }
    assert ctrl["replay_interval_snn_and_linear_replay"] == 10
    assert ctrl["replay_interval_tabular_q"] == 1
    for grp in (
        "snn_unconsolidated_ctrl",
        "snn_step0_slow_ctrl",
        "snn_post_phase0_consolidation",
    ):
        assert len(groups[grp]) <= 3

    built_names = [name for grp in ORDERED_GROUPS for name, _ in groups[grp]]
    card_names = [
        name
        for block in card["independent_variables"]
        for names in block.values()
        for name in names
    ]
    assert len(built_names) == len(card_names) == 14
    assert built_names == card_names


def test_exp0013_split_train_memory_and_seed101_repeatability(tmp_path: Path) -> None:
    mem_cfg = MemoryConfig(
        capacity=120,
        eviction_policy="per_task_fifo",
        replay_policy="task_balanced",
        replay_steps=1,
        replay_interval=10,
    )
    mem = EpisodicMemory(mem_cfg, seed=101)
    with pytest.raises(ValueError, match="split"):
        mem.append(
            MemoryRecord(
                task_id="task_a_southeast",
                env_version="gridworld-v1",
                split="test",
                seed=101,
                step_index=0,
                observation=(0.0, 0.0, 1.0, 1.0),
                action=0,
                reward=-0.02,
                next_observation=(0.0, 0.0, 1.0, 1.0),
                terminated=False,
                checkpoint_ref="test:0",
            )
        )

    tasks = default_continual_tasks()
    res_cfg = MemoryConfig(
        capacity=120,
        eviction_policy="reservoir",
        replay_policy="task_balanced",
        replay_steps=1,
        replay_interval=10,
    )
    configs: list[tuple[str, LearnerConfig]] = [
        (
            "postp0_fifo",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=SNNConfig(hidden_size=16, num_steps=4),
                context=TaskContextConfig(mode="task_head", num_tasks=3),
                memory=mem_cfg,
                target_sync_steps=0,
                post_phase0_trunk_lr_scale=0.1,
            ),
        ),
        (
            "postp0_reservoir",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=SNNConfig(hidden_size=16, num_steps=4),
                context=TaskContextConfig(mode="task_head", num_tasks=3),
                memory=res_cfg,
                target_sync_steps=0,
                post_phase0_trunk_lr_scale=0.1,
            ),
        ),
    ]
    for label, cfg in configs:
        run_a = run_continual_sequence(
            cfg,
            experiment_id=f"EXP-0013-SMOKE-{label.upper()}",
            seed=101,
            episodes_per_phase=3,
            eval_episodes=2,
            tasks=tasks,
            output_dir=tmp_path,
            run_id="repeat-a",
        )
        run_b = run_continual_sequence(
            cfg,
            experiment_id=f"EXP-0013-SMOKE-{label.upper()}",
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
