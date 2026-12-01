"""Switchable exploration strategies for M3 intrinsic motivation experiments.

Intrinsic reward is computed from predictor error and strictly capped by
`ExplorationConfig.intrinsic_max`. Environment reward tracking remains cleanly
separated in the experiment runner/evaluator.
"""

from __future__ import annotations

import random
from collections import deque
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


def _window_ema(values: Sequence[float], alpha: float) -> float:
    """Compute forward EMA over a non-empty finite sequence: m_k = alpha*u_k + (1-alpha)*m_{k-1}."""
    ema = float(values[0])
    one_minus_alpha = 1.0 - alpha
    for value in values[1:]:
        ema = alpha * float(value) + one_minus_alpha * ema
    return ema


class LearningProgressExplorationStrategy:
    """Learning-progress bonus over non-overlapping windows (`experiments/METRICS.md`):

    LP_t = max(0, EMA_alpha(L_old) - EMA_alpha(L_new)),  r_int = min(r_max, beta * LP_t)
    """

    kind: str = "learning_progress"

    def __init__(self, config: ExplorationConfig) -> None:
        self.config = config
        self._window = config.lp_window_size
        self._history: deque[float] = deque(maxlen=2 * self._window)
        self._last_learning_progress: float = 0.0

    @property
    def last_learning_progress(self) -> float:
        return self._last_learning_progress

    def reset_episode(self) -> None:
        # Learning progress tracks prediction-error trajectory across episodes.
        return None

    def select_action(self, q_values: Sequence[float], epsilon: float, rng: random.Random) -> int:
        return epsilon_greedy(q_values, epsilon, rng)

    def compute_intrinsic_reward(self, prediction_error: float | None) -> float:
        if prediction_error is None:
            self._last_learning_progress = 0.0
            return 0.0
        self._history.append(max(0.0, float(prediction_error)))
        if len(self._history) < 2 * self._window:
            self._last_learning_progress = 0.0
            return 0.0
        losses = list(self._history)
        old_ema = _window_ema(losses[: self._window], self.config.lp_ema_alpha)
        new_ema = _window_ema(losses[self._window :], self.config.lp_ema_alpha)
        lp = max(0.0, old_ema - new_ema)
        self._last_learning_progress = lp
        return min(self.config.intrinsic_max, self.config.intrinsic_scale * lp)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "history": list(self._history),
            "last_learning_progress": self._last_learning_progress,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._history.clear()
        for value in state.get("history", ()):
            self._history.append(float(value))
        self._last_learning_progress = float(state.get("last_learning_progress", 0.0))


def build_exploration_strategy(config: ExplorationConfig | None) -> ExplorationStrategy:
    """Instantiate configured exploration strategy (defaults to reward_only)."""
    cfg = config or ExplorationConfig(strategy="reward_only")
    if cfg.strategy == "random":
        return RandomExplorationStrategy()
    if cfg.strategy == "reward_only":
        return RewardOnlyExplorationStrategy()
    if cfg.strategy == "prediction_error":
        return PredictionErrorExplorationStrategy(cfg)
    if cfg.strategy == "learning_progress":
        return LearningProgressExplorationStrategy(cfg)
    raise ValueError(f"Unsupported exploration strategy: {cfg.strategy!r}")
