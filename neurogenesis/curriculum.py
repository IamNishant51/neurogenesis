"""Procedural GridWorld task generator with disjoint train/val/test seed namespaces (T051)."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

from neurogenesis.config.schema import EnvironmentConfig, SplitName
from neurogenesis.environments.gridworld import ACTION_DELTAS
from neurogenesis.experiments.continual import TaskSpec
from neurogenesis.experiments.seeds import derive_seed

TASK_SEED_NAMESPACES: dict[SplitName, str] = {
    "train": "taskgen_train",
    "val": "taskgen_val",
    "test": "taskgen_test",
}


def derive_task_seed(base_seed: int, split: SplitName, task_index: int) -> int:
    """Derive a deterministic 32-bit task-generation seed isolated by split namespace."""
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative.")
    if task_index < 0:
        raise ValueError("task_index must be non-negative.")
    if split not in TASK_SEED_NAMESPACES:
        raise ValueError(f"Unsupported split namespace: {split!r}")
    return derive_seed(base_seed, split, f"{TASK_SEED_NAMESPACES[split]}:{task_index}")


def shortest_path_length(
    width: int,
    height: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    obstacles: tuple[tuple[int, int], ...],
) -> int | None:
    """Return BFS shortest path length in steps, or None if goal is unreachable."""
    blocked = frozenset(obstacles)
    if start in blocked or goal in blocked:
        return None
    if start == goal:
        return 0
    queue: deque[tuple[tuple[int, int], int]] = deque([(start, 0)])
    visited: set[tuple[int, int]] = {start}
    while queue:
        (x, y), dist = queue.popleft()
        for dx, dy in ACTION_DELTAS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            nxt = (nx, ny)
            if nxt in blocked or nxt in visited:
                continue
            if nxt == goal:
                return dist + 1
            visited.add(nxt)
            queue.append((nxt, dist + 1))
    return None


@dataclass(frozen=True)
class GeneratedTask:
    """Procedurally generated GridWorld task alongside its split-isolated provenance."""

    task_spec: TaskSpec
    task_seed: int
    split: SplitName
    task_index: int
    shortest_path_length: int


def _build_task_from_seed(
    task_seed: int,
    *,
    split: SplitName,
    task_index: int,
    width: int = 5,
    height: int = 5,
    max_steps: int = 50,
    min_obstacles: int = 2,
    max_obstacles: int = 5,
    min_manhattan: int = 4,
) -> GeneratedTask:
    if width < 3 or height < 3:
        raise ValueError("width and height must be >= 3.")
    if min_obstacles < 0 or max_obstacles < min_obstacles:
        raise ValueError("Invalid obstacle count range.")
    max_possible_obs = width * height - 2
    if max_obstacles > max_possible_obs:
        raise ValueError("max_obstacles exceeds available non-terminal grid cells.")
    min_manhattan = min(min_manhattan, (width - 1) + (height - 1))

    rng = random.Random(task_seed)
    all_cells = [(x, y) for x in range(width) for y in range(height)]

    for _ in range(128):
        start = rng.choice(all_cells)
        candidates = [
            cell
            for cell in all_cells
            if cell != start and abs(cell[0] - start[0]) + abs(cell[1] - start[1]) >= min_manhattan
        ]
        goal = rng.choice(candidates)
        free_cells = [cell for cell in all_cells if cell not in (start, goal)]
        obs_count = rng.randint(min_obstacles, max_obstacles)
        obstacles = tuple(sorted(rng.sample(free_cells, obs_count)))
        path_len = shortest_path_length(width, height, start, goal, obstacles)
        if path_len is not None:
            env_cfg = EnvironmentConfig(
                width=width,
                height=height,
                max_steps=max_steps,
                start=start,
                goal=goal,
                obstacles=obstacles,
            )
            return GeneratedTask(
                task_spec=TaskSpec(
                    task_id=f"proc_{split}_{task_seed}_{task_index}",
                    environment=env_cfg,
                ),
                task_seed=task_seed,
                split=split,
                task_index=task_index,
                shortest_path_length=path_len,
            )

    raise RuntimeError(f"Failed to sample a solvable GridWorld task for seed={task_seed}.")


class ProceduralTaskGenerator:
    """Training-only procedural GridWorld task generator.

    Enforces `split='train'` so training curriculum generation can never sample from
    validation or test seed namespaces.
    """

    def __init__(
        self,
        *,
        base_seed: int = 0,
        split: SplitName = "train",
        width: int = 5,
        height: int = 5,
        max_steps: int = 50,
        min_obstacles: int = 2,
        max_obstacles: int = 5,
        min_manhattan: int = 4,
    ) -> None:
        if split != "train":
            raise ValueError(
                f"ProceduralTaskGenerator accepts split='train' only; got split={split!r}."
            )
        if base_seed < 0:
            raise ValueError("base_seed must be non-negative.")
        self.base_seed = base_seed
        self.split: SplitName = split
        self.width = width
        self.height = height
        self.max_steps = max_steps
        self.min_obstacles = min_obstacles
        self.max_obstacles = max_obstacles
        self.min_manhattan = min_manhattan

    def generate_task(self, task_index: int) -> GeneratedTask:
        """Deterministically generate one training task from the `train` seed namespace."""
        task_seed = derive_task_seed(self.base_seed, "train", task_index)
        return _build_task_from_seed(
            task_seed,
            split="train",
            task_index=task_index,
            width=self.width,
            height=self.height,
            max_steps=self.max_steps,
            min_obstacles=self.min_obstacles,
            max_obstacles=self.max_obstacles,
            min_manhattan=self.min_manhattan,
        )

    def generate_batch(self, count: int, *, start_index: int = 0) -> tuple[GeneratedTask, ...]:
        """Generate `count` training tasks starting at `start_index`."""
        if count < 1:
            raise ValueError("count must be >= 1.")
        return tuple(self.generate_task(start_index + idx) for idx in range(count))


def generate_heldout_eval_tasks(
    count: int,
    *,
    base_seed: int = 0,
    split: SplitName = "test",
    start_index: int = 0,
    width: int = 5,
    height: int = 5,
    max_steps: int = 50,
    min_obstacles: int = 2,
    max_obstacles: int = 5,
    min_manhattan: int = 4,
) -> tuple[GeneratedTask, ...]:
    """Evaluator-only helper to generate held-out `val` or `test` tasks outside `train`."""
    if split not in ("val", "test"):
        raise ValueError(f"Held-out evaluator generator requires 'val' or 'test', got {split!r}.")
    if count < 1:
        raise ValueError("count must be >= 1.")
    return tuple(
        _build_task_from_seed(
            derive_task_seed(base_seed, split, start_index + idx),
            split=split,
            task_index=start_index + idx,
            width=width,
            height=height,
            max_steps=max_steps,
            min_obstacles=min_obstacles,
            max_obstacles=max_obstacles,
            min_manhattan=min_manhattan,
        )
        for idx in range(count)
    )
