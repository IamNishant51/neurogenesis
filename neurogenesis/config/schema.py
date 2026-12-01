"""Typed experiment configuration schemas with explicit validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SplitName = Literal["train", "val", "test"]
LearnerKind = Literal["random", "tabular_q", "linear_rate", "snn_fixed", "snn_surrogate"]
PlasticityRule = Literal["fixed"]


@dataclass(frozen=True)
class PlasticityConfig:
    """Typed control configuration for synaptic plasticity rules."""

    rule: PlasticityRule = "fixed"
    enabled: bool = False

    def __post_init__(self) -> None:
        if self.rule == "fixed" and self.enabled:
            raise ValueError("Fixed-weight control requires enabled=False.")
        if self.rule != "fixed" and not self.enabled:
            raise ValueError(f"Plasticity rule {self.rule!r} requires enabled=True.")


@dataclass(frozen=True)
class SNNConfig:
    """Configuration for M1 LIF spiking network dynamics and topology."""

    hidden_size: int = 32
    num_steps: int = 8
    tau_m_ms: float = 20.0
    v_rest_mv: float = -70.0
    v_th_mv: float = -55.0
    v_reset_mv: float = -75.0
    r_m_mohm: float = 10.0
    dt_ms: float = 1.0
    refractory_ms: float = 2.0
    input_scale_na: float = 4.0
    surrogate_slope: float = 10.0

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be >= 1.")
        if self.num_steps < 1:
            raise ValueError("num_steps must be >= 1.")
        if self.tau_m_ms <= 0.0:
            raise ValueError("tau_m_ms must be > 0.")
        if self.r_m_mohm <= 0.0:
            raise ValueError("r_m_mohm must be > 0.")
        if self.dt_ms <= 0.0 or self.dt_ms > self.tau_m_ms:
            raise ValueError("dt_ms must satisfy 0 < dt_ms <= tau_m_ms.")
        if self.refractory_ms < 0.0:
            raise ValueError("refractory_ms must be >= 0.")
        if self.v_th_mv <= self.v_rest_mv or self.v_th_mv <= self.v_reset_mv:
            raise ValueError("v_th_mv must be greater than v_rest_mv and v_reset_mv.")
        if self.input_scale_na <= 0.0:
            raise ValueError("input_scale_na must be > 0.")
        if self.surrogate_slope <= 0.0:
            raise ValueError("surrogate_slope must be > 0.")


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
    """Configuration for M0/M1 baseline learners."""

    kind: LearnerKind = "tabular_q"
    learning_rate: float = 0.25
    discount: float = 0.95
    epsilon: float = 0.1
    snn: SNNConfig | None = None
    plasticity: PlasticityConfig | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("random", "tabular_q", "linear_rate", "snn_fixed", "snn_surrogate"):
            raise ValueError(f"Unsupported learner kind: {self.kind!r}")
        if not (0.0 < self.learning_rate <= 1.0):
            raise ValueError("learning_rate must be in (0, 1].")
        if not (0.0 <= self.discount <= 1.0):
            raise ValueError("discount must be in [0, 1].")
        if not (0.0 <= self.epsilon <= 1.0):
            raise ValueError("epsilon must be in [0, 1].")
        if (
            self.kind == "snn_fixed"
            and self.plasticity is not None
            and (self.plasticity.rule != "fixed" or self.plasticity.enabled)
        ):
            raise ValueError(
                "snn_fixed control condition requires fixed rule with plasticity disabled."
            )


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
