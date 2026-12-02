"""Smoke tests for EXP-0004 preregistered card and M4 continual replay repeatability (T043)."""

from __future__ import annotations

from pathlib import Path

import yaml

from neurogenesis.config import LearnerConfig, MemoryConfig, SNNConfig
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence


def test_exp0004_card_and_report_exist_with_required_protocol_fields() -> None:
    card_path = Path("experiments/cards/EXP-0004-m4-replay-ablation.yaml")
    report_path = Path("experiments/reports/EXP-0004-m4-replay-ablation.md")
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
    assert "tabular_q_no_memory" in card["baselines"]
    assert "snn_surrogate_no_memory" in card["baselines"]
    assert report_path.is_file()


def test_same_seed_continual_replay_reproduces_identically(tmp_path: Path) -> None:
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
    )
    tasks = default_continual_tasks()
    run_a = run_continual_sequence(
        cfg,
        experiment_id="EXP-0004-SMOKE-REPEAT",
        seed=101,
        episodes_per_phase=3,
        eval_episodes=2,
        tasks=tasks,
        output_dir=tmp_path,
        run_id="repeat-a",
    )
    run_b = run_continual_sequence(
        cfg,
        experiment_id="EXP-0004-SMOKE-REPEAT",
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
    assert run_a.mean_transfer_vs_scratch == run_b.mean_transfer_vs_scratch
    assert run_a.memory_bytes_stored == run_b.memory_bytes_stored > 0
    assert run_a.replay_steps == run_b.replay_steps > 0
