"""Minimal typed environment interface decoupled from learner internals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

Observation = tuple[float, ...]


@dataclass(frozen=True)
class StepResult:
    """Single environment transition returned by Environment.step."""

    observation: Observation
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


class Environment(Protocol):
    """Protocol implemented by deterministic synthetic environments."""

    @property
    def action_count(self) -> int:
        """Number of discrete legal actions (indexed 0..action_count-1)."""

    @property
    def observation_dim(self) -> int:
        """Fixed length of returned observation tuples."""

    def reset(self, seed: int | None = None) -> Observation:
        """Reset episode state deterministically and return initial observation."""

    def step(self, action: int) -> StepResult:
        """Advance environment by one discrete action."""
