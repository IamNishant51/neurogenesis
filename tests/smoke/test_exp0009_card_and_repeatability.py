"""Smoke tests for EXP-0009 card, group wiring, and per_task_fifo Task-IL repeatability."""

from __future__ import annotations

from pathlib import Path

import yaml

from neurogenesis.config import LearnerConfig, MemoryConfig, SNNConfig, TaskContextConfig
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence


def test_exp0009_card_exists_with_required_protocol_fields() -> None:
    card_path = Path("experiments/cards/EXP-0009-phase2-per-task-replay-curation.yaml")
    report_path = Path("experiments/reports/EXP-0009-phase2-per-task-replay-curation.md")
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
    assert card["id"] == "EXP-0009"
    assert card["status"] in ("approved", "complete")
    assert len(card["seeds"]) >= 5
    assert "linear_rate_task_head_replay_reservoir_balanced" in card["baselines"]
    assert report_path.is_file()

    from experiments.run_exp0009 import _build_condition_groups

    groups, _ = _build_condition_groups(card)
    built_names = [
        name for grp in ("fast", "snn_task_head", "snn_onehot") for name, _ in groups[grp]
    ]
    card_names = [
        name
        for block in card["independent_variables"]
        for names in block.values()
        for name in names
    ]
    assert len(built_names) == len(card_names) == 15
    assert built_names == card_names


def test_exp0009_same_seed_per_task_fifo_reproduces_identically(tmp_path: Path) -> None:
    tasks = default_continual_tasks()
    replay_mem = MemoryConfig(
        capacity=120,
        eviction_policy="per_task_fifo",
        replay_policy="task_balanced",
        replay_steps=1,
    )
    for mode in ("onehot_input", "task_head"):
        cfg = LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            discount=0.95,
            epsilon=0.1,
            snn=SNNConfig(hidden_size=16, num_steps=4),
            context=TaskContextConfig(mode=mode, num_tasks=3),
            memory=replay_mem,
        )
        run_a = run_continual_sequence(
            cfg,
            experiment_id=f"EXP-0009-SMOKE-{mode.upper()}",
            seed=101,
            episodes_per_phase=3,
            eval_episodes=2,
            tasks=tasks,
            output_dir=tmp_path,
            run_id="repeat-a",
        )
        run_b = run_continual_sequence(
            cfg,
            experiment_id=f"EXP-0009-SMOKE-{mode.upper()}",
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
        assert run_a.replay_steps == run_b.replay_steps > 0
