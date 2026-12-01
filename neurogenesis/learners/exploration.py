"""Switchable exploration strategies for M3 intrinsic motivation experiments.

Intrinsic reward is computed from predictor error and strictly capped by
`ExplorationConfig.intrinsic_max`. Environment reward tracking remains cleanly
separated in the experiment runner/evaluator.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any, Protocol

from neurogenesis.config.schema import ExplorationConfig


def epsilon_greedy(q_values: Sequence[float], epsilon: float, rng: random.Random) -> int:
    """Deterministic tie-breaking epsilon-greedy discrete action selection."""
    if rng.random() < epsilon:
        return rng.randrange(len(q_values))
    best_val = max(q_values)
    best_actions = [idx for idx, val in enumerate(q_values) if val == best_val]
    return rng.choice(best_actions)


class ExplorationStrategy(Protocol):
    """Protocol for modular exploration/intrinsic-reward conditions."""

    kind: str

    def reset_episode(self) -> None:
        """Reset any per-episode exploration state."""

    def select_action(self, q_values: Sequence[float], epsilon: float, rng: random.Random) -> int:
        """Select a discrete action index from Q-values."""

    def compute_intrinsic_reward(self, prediction_error: float | None) -> float:
        """Return bounded intrinsic reward from online transition feedback."""

    def state_dict(self) -> dict[str, Any]:
        """Serialize mutable strategy state."""

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore mutable strategy state."""


class RandomExplorationStrategy:
    """Uniform random action selection with zero intrinsic reward."""

    kind: str = "random"

    def reset_episode(self) -> None:
        return None

    def select_action(self, q_values: Sequence[float], epsilon: float, rng: random.Random) -> int:
        _ = epsilon
        return rng.randrange(len(q_values))

    def compute_intrinsic_reward(self, prediction_error: float | None) -> float:
        _ = prediction_error
        return 0.0

    def state_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        _ = state


class RewardOnlyExplorationStrategy:
    """Extrinsic reward-only epsilon-greedy exploration with zero intrinsic bonus."""

    kind: str = "reward_only"

    def reset_episode(self) -> None:
        return None

    def select_action(self, q_values: Sequence[float], epsilon: float, rng: random.Random) -> int:
        return epsilon_greedy(q_values, epsilon, rng)

    def compute_intrinsic_reward(self, prediction_error: float | None) -> float:
        _ = prediction_error
        return 0.0

    def state_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        _ = state


class PredictionErrorExplorationStrategy:
    """Capped prediction-error intrinsic bonus: r_int = min(r_max, beta * L_t)."""

    kind: str = "prediction_error"

    def __init__(self, config: ExplorationConfig) -> None:
        self.config = config

    def reset_episode(self) -> None:
        return None

    def select_action(self, q_values: Sequence[float], epsilon: float, rng: random.Random) -> int:
        return epsilon_greedy(q_values, epsilon, rng)

    def compute_intrinsic_reward(self, prediction_error: float | None) -> float:
        if prediction_error is None:
            return 0.0
        raw = self.config.intrinsic_scale * max(0.0, float(prediction_error))
        return min(self.config.intrinsic_max, raw)

    def state_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        _ = state


def build_exploration_strategy(config: ExplorationConfig | None) -> ExplorationStrategy:
    """Instantiate configured exploration strategy (defaults to reward_only)."""
    cfg = config or ExplorationConfig(strategy="reward_only")
    if cfg.strategy == "random":
        return RandomExplorationStrategy()
    if cfg.strategy == "reward_only":
        return RewardOnlyExplorationStrategy()
    if cfg.strategy == "prediction_error":
        return PredictionErrorExplorationStrategy(cfg)
    raise ValueError(f"Unsupported exploration strategy: {cfg.strategy!r}")
