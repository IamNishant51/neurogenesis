"""Typed experiment configuration schemas with explicit validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SplitName = Literal["train", "val", "test"]
LearnerKind = Literal["random", "tabular_q", "linear_rate"]


@dataclass(frozen=True)
class EnvironmentConfig:
    """Configuration for a deterministic synthetic grid-world environment."""

    name: str = "gridworld"
    width: int = 5
    height: int = 5
    max_steps: int = 50
    start: tuple[int, int] = (0, 0)
    goal: tuple[int, int] = (4, 4)
    obstacles: tuple[tuple[int, int], ...] = ((1, 1), (2, 2), (3, 1))
    step_penalty: float = -0.02
    goal_reward: float = 1.0

    def __post_init__(self) -> None:
        if self.name != "gridworld":
            raise ValueError(f"Unsupported M0 environment: {self.name!r}")
        if self.width < 2 or self.height < 2:
            raise ValueError("Grid dimensions must be at least 2x2.")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1.")
        for label, coord in (("start", self.start), ("goal", self.goal)):
            x, y = coord
            if not (0 <= x < self.width and 0 <= y < self.height):
                raise ValueError(f"{label} {coord} is outside {self.width}x{self.height} grid.")
        if self.start == self.goal:
            raise ValueError("start and goal must be distinct coordinates.")
        for obs in self.obstacles:
            ox, oy = obs
            if not (0 <= ox < self.width and 0 <= oy < self.height):
                raise ValueError(f"Obstacle {obs} is outside grid bounds.")
            if obs == self.start or obs == self.goal:
                raise ValueError(f"Obstacle {obs} cannot overlap start or goal.")


@dataclass(frozen=True)
class LearnerConfig:
    """Configuration for M0 baseline learners."""

    kind: LearnerKind = "tabular_q"
    learning_rate: float = 0.25
    discount: float = 0.95
    epsilon: float = 0.1

    def __post_init__(self) -> None:
        if self.kind not in ("random", "tabular_q", "linear_rate"):
            raise ValueError(f"Unsupported learner kind: {self.kind!r}")
        if not (0.0 < self.learning_rate <= 1.0):
            raise ValueError("learning_rate must be in (0, 1].")
        if not (0.0 <= self.discount <= 1.0):
            raise ValueError("discount must be in [0, 1].")
        if not (0.0 <= self.epsilon <= 1.0):
            raise ValueError("epsilon must be in [0, 1].")


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level typed experiment configuration."""

    schema_version: int = 1
    experiment_id: str = "EXP-0000-smoke"
    seed: int = 42
    split: SplitName = "train"
    episodes: int = 20
    output_dir: str = "artifacts"
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    learner: LearnerConfig = field(default_factory=LearnerConfig)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"Unsupported config schema_version: {self.schema_version}")
        if not self.experiment_id.strip():
            raise ValueError("experiment_id must be non-empty.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {self.split!r}")
        if self.episodes < 1:
            raise ValueError("episodes must be >= 1.")
        if not self.output_dir.strip():
            raise ValueError("output_dir must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON/YAML-compatible dictionary."""
        data = asdict(self)
        data["environment"]["start"] = list(self.environment.start)
        data["environment"]["goal"] = list(self.environment.goal)
        data["environment"]["obstacles"] = [list(obs) for obs in self.environment.obstacles]
        return data

    def config_hash(self) -> str:
        """Compute deterministic SHA-256 hash of canonicalized configuration."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
