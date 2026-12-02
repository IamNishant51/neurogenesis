"""Unit tests for task difficulty, diversity statistics, and test-leakage prevention (T052)."""

from __future__ import annotations

import pytest

from neurogenesis.config import EnvironmentConfig
from neurogenesis.curriculum import (
    GeneratedTask,
    ProceduralTaskGenerator,
    compute_task_diversity,
    generate_heldout_eval_tasks,
    task_difficulty,
    verify_no_task_leakage,
)
from neurogenesis.experiments import default_continual_tasks


def test_task_difficulty_matches_metrics_formula() -> None:
    # task_a_southeast: 5x5, start=(0,0), goal=(4,4), d*=8, d_man=8, |O|=3
    # L_hat = 8/8 = 1.0, delta = 0.0, rho_hat = 3 / (0.5 * 23) = 6/23
    # Difficulty = 0.5*1.0 + 0.3*0.0 + 0.2*(6/23) = 0.552174
    tasks = default_continual_tasks()
    diff_a = task_difficulty(tasks[0].environment)
    assert diff_a == pytest.approx(0.552174, abs=1e-5)

    # task_c_center_wall: 5x5, start=(0,2), goal=(4,2), d*=8, d_man=4, |O|=4
    # L_hat = 8/8 = 1.0, delta = (8-4)/4 = 1.0, rho_hat = 4 / 11.5 = 8/23
    # Difficulty = 0.5*1.0 + 0.3*1.0 + 0.2*(8/23) = 0.869565
    diff_c = task_difficulty(tasks[2].environment)
    assert diff_c == pytest.approx(0.869565, abs=1e-5)
    assert diff_c > diff_a

    # Unsolvable grid raises ValueError.
    blocked_env = EnvironmentConfig(
        width=4,
        height=4,
        start=(0, 0),
        goal=(3, 3),
        obstacles=((0, 1), (1, 0)),
    )
    with pytest.raises(ValueError, match="unsolvable"):
        task_difficulty(blocked_env)


def test_generated_training_batch_diversity_statistics() -> None:
    gen = ProceduralTaskGenerator(base_seed=2026)
    batch = gen.generate_batch(30)
    stats = compute_task_diversity(batch)
    assert stats["count"] == 30
    assert stats["unique_layout_ratio"] >= 0.9
    assert stats["unique_starts"] >= 10
    assert stats["unique_goals"] >= 10
    assert stats["unique_obstacle_sets"] >= 25
    assert 0.2 <= stats["difficulty"]["mean"] <= 0.9
    assert stats["difficulty"]["std"] > 0.0
    assert stats["shortest_path_length"]["min"] >= 4.0


def test_no_generated_training_task_equals_or_derives_from_heldout_test_task() -> None:
    for base_seed in (42, 101, 2026):
        train_tasks = ProceduralTaskGenerator(base_seed=base_seed).generate_batch(25)
        test_tasks = generate_heldout_eval_tasks(25, base_seed=base_seed, split="test")
        val_tasks = generate_heldout_eval_tasks(25, base_seed=base_seed, split="val")
        fixed_tasks = default_continual_tasks()

        verify_no_task_leakage(train_tasks, test_tasks)
        verify_no_task_leakage(train_tasks, val_tasks)
        verify_no_task_leakage(train_tasks, fixed_tasks)

    # Verify leakage detector catches equal layout and seed derivation violations.
    train_one = ProceduralTaskGenerator(base_seed=101).generate_task(0)
    cloned_test = GeneratedTask(
        task_spec=train_one.task_spec.__class__(
            task_id="heldout_clone",
            environment=train_one.task_spec.environment,
        ),
        task_seed=999999,
        split="test",
        task_index=0,
        shortest_path_length=train_one.shortest_path_length,
    )
    with pytest.raises(ValueError, match="Layout leakage"):
        verify_no_task_leakage((train_one,), (cloned_test,))

    shared_seed_test = GeneratedTask(
        task_spec=train_one.task_spec.__class__(
            task_id="heldout_shared_seed",
            environment=default_continual_tasks()[0].environment,
        ),
        task_seed=train_one.task_seed,
        split="test",
        task_index=0,
        shortest_path_length=8,
    )
    with pytest.raises(ValueError, match="Seed leakage"):
        verify_no_task_leakage((train_one,), (shared_seed_test,))
