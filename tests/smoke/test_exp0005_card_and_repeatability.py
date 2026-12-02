"""Smoke tests for EXP-0005 preregistered card and M5 meta-controller repeatability (T053)."""

from __future__ import annotations

from pathlib import Path

import yaml

from neurogenesis.config import (
    LearnerConfig,
    MemoryConfig,
    MetaBound,
    MetaControllerConfig,
    SNNConfig,
)
from neurogenesis.curriculum import generate_heldout_eval_tasks
from neurogenesis.experiments import run_continual_sequence


def test_exp0005_card_and_report_exist_with_required_protocol_fields() -> None:
    card_path = Path("experiments/cards/EXP-0005-m5-meta-transfer.yaml")
    report_path = Path("experiments/reports/EXP-0005-m5-meta-transfer.md")
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    for key in (
        "id",
        "status",
        "question",
        "hypothesis",
        "baselines",
        "primary_metrics",
        "seeds",
        "analysis_plan",
    ):
        assert key in card
    assert len(card["seeds"]) >= 5
    assert "linear_rate_frozen" in card["baselines"]
    assert "snn_surrogate_frozen" in card["baselines"]
    assert report_path.is_file()


def test_same_seed_meta_continual_reproduces_metrics_and_logs(tmp_path: Path) -> None:
    cfg = LearnerConfig(
        kind="snn_surrogate",
        learning_rate=0.01,
        discount=0.95,
        epsilon=0.1,
        snn=SNNConfig(hidden_size=16, num_steps=4),
        memory=MemoryConfig(
            capacity=120,
            eviction_policy="reservoir",
            replay_policy="task_balanced",
            replay_steps=1,
        ),
        meta=MetaControllerConfig(
            enabled=True,
            update_interval_episodes=2,
            regression_tolerance=0.02,
            bounds=(
                MetaBound("learning_rate", 0.005, 0.03, 0.005),
                MetaBound("replay_steps", 0, 2, 1),
            ),
        ),
    )
    tasks = tuple(g.task_spec for g in generate_heldout_eval_tasks(3, base_seed=9000, split="test"))
    run_a = run_continual_sequence(
        cfg,
        experiment_id="EXP-0005-SMOKE-REPEAT",
        seed=101,
        episodes_per_phase=4,
        eval_episodes=2,
        tasks=tasks,
        output_dir=tmp_path,
        run_id="repeat-a",
    )
    run_b = run_continual_sequence(
        cfg,
        experiment_id="EXP-0005-SMOKE-REPEAT",
        seed=101,
        episodes_per_phase=4,
        eval_episodes=2,
        tasks=tasks,
        output_dir=tmp_path,
        run_id="repeat-b",
    )
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.return_matrix == run_b.return_matrix
    assert run_a.mean_forgetting == run_b.mean_forgetting
    assert run_a.mean_transfer_vs_scratch == run_b.mean_transfer_vs_scratch
    assert run_a.meta_change_count == run_b.meta_change_count >= 5
    assert run_a.meta_change_log == run_b.meta_change_log
