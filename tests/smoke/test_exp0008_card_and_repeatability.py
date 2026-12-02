"""Smoke tests for EXP-0008 card/report and Task-IL context replay repeatability."""

from __future__ import annotations

from pathlib import Path

import yaml

from neurogenesis.config import LearnerConfig, MemoryConfig, SNNConfig, TaskContextConfig
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence


def test_exp0008_card_and_report_exist_with_required_protocol_fields() -> None:
    card_path = Path("experiments/cards/EXP-0008-phase2-task-context-replay.yaml")
    report_path = Path("experiments/reports/EXP-0008-phase2-task-context-replay.md")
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
    assert card["id"] == "EXP-0008"
    assert card["status"] in ("approved", "complete")
    assert len(card["seeds"]) >= 5
    assert "snn_surrogate_none_replay_reservoir_balanced" in card["baselines"]
    assert report_path.is_file()


def test_exp0008_same_seed_onehot_and_task_head_reproduce_identically(tmp_path: Path) -> None:
    tasks = default_continual_tasks()
    replay_mem = MemoryConfig(
        capacity=120,
        eviction_policy="reservoir",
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
            experiment_id=f"EXP-0008-SMOKE-{mode.upper()}",
            seed=101,
            episodes_per_phase=3,
            eval_episodes=2,
            tasks=tasks,
            output_dir=tmp_path,
            run_id="repeat-a",
        )
        run_b = run_continual_sequence(
            cfg,
            experiment_id=f"EXP-0008-SMOKE-{mode.upper()}",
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
        assert run_a.parameter_count == run_b.parameter_count > 0
        assert run_a.replay_steps == run_b.replay_steps > 0
