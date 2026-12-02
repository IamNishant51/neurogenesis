"""Unit tests for training-only procedural task generator and seed namespaces (T051)."""

from __future__ import annotations

import pytest

from neurogenesis.curriculum import (
    ProceduralTaskGenerator,
    derive_task_seed,
    generate_heldout_eval_tasks,
    shortest_path_length,
)
from neurogenesis.environments import GridWorld


def test_task_seed_namespaces_are_disjoint() -> None:
    train_seeds: set[int] = set()
    val_seeds: set[int] = set()
    test_seeds: set[int] = set()
    for base_seed in (0, 1, 42, 101, 2026):
        for idx in range(50):
            train_seeds.add(derive_task_seed(base_seed, "train", idx))
            val_seeds.add(derive_task_seed(base_seed, "val", idx))
            test_seeds.add(derive_task_seed(base_seed, "test", idx))
    assert len(train_seeds) == 250
    assert len(val_seeds) == 250
    assert len(test_seeds) == 250
    assert train_seeds.isdisjoint(val_seeds)
    assert train_seeds.isdisjoint(test_seeds)
    assert val_seeds.isdisjoint(test_seeds)


def test_generator_enforces_split_restrictions() -> None:
    with pytest.raises(ValueError, match="split='train' only"):
        ProceduralTaskGenerator(base_seed=101, split="val")
    with pytest.raises(ValueError, match="split='train' only"):
        ProceduralTaskGenerator(base_seed=101, split="test")
    with pytest.raises(ValueError, match="'val' or 'test'"):
        generate_heldout_eval_tasks(3, base_seed=101, split="train")


def test_generated_tasks_are_deterministic_and_solvable() -> None:
    gen_a = ProceduralTaskGenerator(base_seed=101)
    gen_b = ProceduralTaskGenerator(base_seed=101)
    batch_a = gen_a.generate_batch(10)
    batch_b = gen_b.generate_batch(10)
    assert batch_a == batch_b

    for item in batch_a:
        cfg = item.task_spec.environment
        assert item.split == "train"
        assert item.shortest_path_length >= 4
        assert (
            shortest_path_length(cfg.width, cfg.height, cfg.start, cfg.goal, cfg.obstacles)
            == item.shortest_path_length
        )
        env = GridWorld(cfg, split="train", seed=item.task_seed)
        obs = env.reset()
        assert len(obs) == 6
