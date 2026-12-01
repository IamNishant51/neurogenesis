"""Deterministic 2D toy grid-world environment.

Observation interface:
    Tuple of 6 floats in [0.0, 1.0]:
    (x_norm, y_norm, blocked_up, blocked_right, blocked_down, blocked_left)
    where x_norm = x / (width - 1), y_norm = y / (height - 1), and each
    blocked_* entry is 1.0 if moving in that direction hits a wall or obstacle,
    else 0.0. No goal coordinates or hidden evaluator labels are exposed.

Action interface:
    Discrete integer in {0, 1, 2, 3}:
    0 = UP (0, -1), 1 = RIGHT (1, 0), 2 = DOWN (0, 1), 3 = LEFT (-1, 0).
    Moving into a boundary or obstacle leaves position unchanged.

Reward and termination interface:
    Reaching `goal` yields `goal_reward` (default +1.0) and sets `terminated=True`.
    All other steps yield `step_penalty` (default -0.02).
    Reaching `max_steps` without reaching `goal` sets `truncated=True`.
"""

from __future__ import annotations

import random

from neurogenesis.config.schema import EnvironmentConfig, SplitName
from neurogenesis.environments.base import Observation, StepResult

ACTION_NAMES: tuple[str, ...] = ("UP", "RIGHT", "DOWN", "LEFT")
ACTION_DELTAS: tuple[tuple[int, int], ...] = (
    (0, -1),  # 0: UP
    (1, 0),  # 1: RIGHT
    (0, 1),  # 2: DOWN
    (-1, 0),  # 3: LEFT
)


class GridWorld:
    """Deterministic 2D grid-world with obstacles, step limit, and split isolation."""

    def __init__(
        self,
        config: EnvironmentConfig | None = None,
        *,
        split: SplitName = "train",
        seed: int = 0,
    ) -> None:
        self.config = config or EnvironmentConfig()
        self.split = split
        self._obstacles = frozenset(self.config.obstacles)
        self._rng = random.Random(seed)
        self._pos: tuple[int, int] = self.config.start
        self._steps = 0
        self._done = False

    @property
    def action_count(self) -> int:
        return len(ACTION_DELTAS)

    @property
    def observation_dim(self) -> int:
        return 6 + self.config.noise_dim

    @property
    def position(self) -> tuple[int, int]:
        """Current (x, y) agent coordinates."""
        return self._pos

    def _is_blocked(self, x: int, y: int) -> bool:
        if not (0 <= x < self.config.width and 0 <= y < self.config.height):
            return True
        return (x, y) in self._obstacles

    def _observe(self) -> Observation:
        x, y = self._pos
        x_norm = x / (self.config.width - 1)
        y_norm = y / (self.config.height - 1)
        blocked = tuple(
            1.0 if self._is_blocked(x + dx, y + dy) else 0.0 for dx, dy in ACTION_DELTAS
        )
        if self.config.noise_dim == 0:
            return (x_norm, y_norm, *blocked)
        if self.config.distractor_cell is None or self._pos == self.config.distractor_cell:
            noise = tuple(self._rng.random() for _ in range(self.config.noise_dim))
        else:
            noise = (0.0,) * self.config.noise_dim
        return (x_norm, y_norm, *blocked, *noise)

    def reset(self, seed: int | None = None) -> Observation:
        """Reset agent to start position and optionally reseed environment RNG."""
        if seed is not None:
            if seed < 0:
                raise ValueError("seed must be non-negative.")
            self._rng = random.Random(seed)
        self._pos = self.config.start
        self._steps = 0
        self._done = False
        return self._observe()

    def step(self, action: int) -> StepResult:
        """Execute one action and return (observation, reward, terminated, truncated, info)."""
        if self._done:
            raise RuntimeError("Episode has ended; call reset() before step().")
        if not isinstance(action, int) or isinstance(action, bool):
            raise TypeError(f"Action must be an int, got {type(action).__name__}.")
        if not (0 <= action < self.action_count):
            raise ValueError(f"Action {action} out of range [0, {self.action_count - 1}].")

        dx, dy = ACTION_DELTAS[action]
        nx, ny = self._pos[0] + dx, self._pos[1] + dy
        if not self._is_blocked(nx, ny):
            self._pos = (nx, ny)

        self._steps += 1
        terminated = self._pos == self.config.goal
        truncated = not terminated and self._steps >= self.config.max_steps
        self._done = terminated or truncated
        reward = self.config.goal_reward if terminated else self.config.step_penalty

        return StepResult(
            observation=self._observe(),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={
                "steps": self._steps,
                "split": self.split,
                "at_distractor": self._pos == self.config.distractor_cell,
            },
        )
