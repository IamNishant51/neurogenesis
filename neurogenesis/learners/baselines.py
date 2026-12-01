"""Minimal M0 baseline policies: random, tabular Q-learning, and linear rate baseline."""

from __future__ import annotations

import math
import random
from typing import Protocol

from neurogenesis.config.schema import LearnerConfig, PlasticityConfig, PlasticityRule
from neurogenesis.learners.snn import SNNQLearner

Observation = tuple[float, ...]


class Policy(Protocol):
    """Minimal online learner/policy interface operating on observations and rewards only."""

    def reset_episode(self) -> None:
        """Reset any per-episode ephemeral state."""

    def act(self, observation: Observation) -> int:
        """Select a discrete action index from the current observation."""

    def observe(
        self,
        observation: Observation,
        action: int,
        reward: float,
        next_observation: Observation,
        terminated: bool,
    ) -> float:
        """Update learner state from a single transition and return scalar TD error."""


def _epsilon_greedy(q_values: list[float], epsilon: float, rng: random.Random) -> int:
    if rng.random() < epsilon:
        return rng.randrange(len(q_values))
    best_val = max(q_values)
    best_actions = [idx for idx, val in enumerate(q_values) if val == best_val]
    return rng.choice(best_actions)


class RandomPolicy:
    """Uniform random policy establishing the non-learning reward floor."""

    def __init__(self, action_count: int, seed: int) -> None:
        if action_count < 1:
            raise ValueError("action_count must be >= 1.")
        self.action_count = action_count
        self._rng = random.Random(seed)

    def reset_episode(self) -> None:
        return None

    def act(self, observation: Observation) -> int:
        _ = observation
        return self._rng.randrange(self.action_count)

    def observe(
        self,
        observation: Observation,
        action: int,
        reward: float,
        next_observation: Observation,
        terminated: bool,
    ) -> float:
        _ = (observation, action, reward, next_observation, terminated)
        return 0.0


class TabularQLearner:
    """Deterministic tabular Q-learning baseline over quantized observation keys."""

    def __init__(
        self,
        action_count: int,
        *,
        learning_rate: float = 0.25,
        discount: float = 0.95,
        epsilon: float = 0.1,
        seed: int = 0,
    ) -> None:
        self.action_count = action_count
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self._rng = random.Random(seed)
        self._q_table: dict[tuple[float, ...], list[float]] = {}

    @staticmethod
    def _state_key(observation: Observation) -> tuple[float, ...]:
        return tuple(round(v, 6) for v in observation)

    def _row(self, key: tuple[float, ...]) -> list[float]:
        row = self._q_table.get(key)
        if row is None:
            row = [0.0] * self.action_count
            self._q_table[key] = row
        return row

    def reset_episode(self) -> None:
        return None

    def act(self, observation: Observation) -> int:
        q_values = self._row(self._state_key(observation))
        return _epsilon_greedy(q_values, self.epsilon, self._rng)

    def observe(
        self,
        observation: Observation,
        action: int,
        reward: float,
        next_observation: Observation,
        terminated: bool,
    ) -> float:
        s_key = self._state_key(observation)
        ns_key = self._state_key(next_observation)
        q_s = self._row(s_key)
        next_max = 0.0 if terminated else max(self._row(ns_key))
        target = reward + self.discount * next_max
        td_error = target - q_s[action]
        q_s[action] += self.learning_rate * td_error
        return abs(td_error)


class LinearRateLearner:
    """Simple non-spiking linear rate-unit baseline with semi-gradient TD(0) updates.

    Each action unit computes a bounded firing-rate-like value `tanh(w_a · [1, obs])`
    scaled by `q_scale`, updated via semi-gradient TD(0). No biological claim is made;
    this serves strictly as an M0 non-spiking rate baseline.
    """

    def __init__(
        self,
        observation_dim: int,
        action_count: int,
        *,
        learning_rate: float = 0.1,
        discount: float = 0.95,
        epsilon: float = 0.1,
        seed: int = 0,
    ) -> None:
        if observation_dim < 1 or action_count < 1:
            raise ValueError("observation_dim and action_count must be >= 1.")
        self.observation_dim = observation_dim
        self.action_count = action_count
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self._rng = random.Random(seed)
        self._weights: list[list[float]] = [
            [self._rng.uniform(-0.05, 0.05) for _ in range(observation_dim + 1)]
            for _ in range(action_count)
        ]

    def _features(self, observation: Observation) -> tuple[float, ...]:
        if len(observation) != self.observation_dim:
            raise ValueError(
                f"Expected observation_dim={self.observation_dim}, got {len(observation)}."
            )
        return (1.0, *observation)

    def _q_values(self, features: tuple[float, ...]) -> list[float]:
        values: list[float] = []
        for w in self._weights:
            dot = sum(wi * xi for wi, xi in zip(w, features, strict=True))
            values.append(math.tanh(dot))
        return values

    def reset_episode(self) -> None:
        return None

    def act(self, observation: Observation) -> int:
        features = self._features(observation)
        return _epsilon_greedy(self._q_values(features), self.epsilon, self._rng)

    def observe(
        self,
        observation: Observation,
        action: int,
        reward: float,
        next_observation: Observation,
        terminated: bool,
    ) -> float:
        features = self._features(observation)
        q_cur = self._q_values(features)[action]
        next_max = 0.0 if terminated else max(self._q_values(self._features(next_observation)))
        target = reward + self.discount * next_max
        td_error = target - q_cur
        grad_scale = 1.0 - q_cur * q_cur  # derivative of tanh
        step = self.learning_rate * td_error * grad_scale
        w_a = self._weights[action]
        for idx, xi in enumerate(features):
            w_a[idx] = max(-10.0, min(10.0, w_a[idx] + step * xi))
        return abs(td_error)


def build_learner(
    config: LearnerConfig,
    *,
    observation_dim: int,
    action_count: int,
    seed: int,
) -> Policy:
    """Instantiate a configured M0 baseline policy."""
    if config.kind == "random":
        return RandomPolicy(action_count=action_count, seed=seed)
    if config.kind == "tabular_q":
        return TabularQLearner(
            action_count=action_count,
            learning_rate=config.learning_rate,
            discount=config.discount,
            epsilon=config.epsilon,
            seed=seed,
        )
    if config.kind == "linear_rate":
        return LinearRateLearner(
            observation_dim=observation_dim,
            action_count=action_count,
            learning_rate=config.learning_rate,
            discount=config.discount,
            epsilon=config.epsilon,
            seed=seed,
        )
    if config.kind in ("snn_fixed", "snn_surrogate"):
        return SNNQLearner(
            observation_dim=observation_dim,
            action_count=action_count,
            snn_config=config.snn,
            plasticity_config=config.plasticity,
            prediction_config=config.prediction,
            learning_rate=config.learning_rate,
            discount=config.discount,
            epsilon=config.epsilon,
            trainable=(config.kind == "snn_surrogate"),
            seed=seed,
        )
    if config.kind in ("snn_stdp", "snn_rstdp"):
        default_rule: PlasticityRule = "stdp" if config.kind == "snn_stdp" else "rstdp"
        plasticity = config.plasticity or PlasticityConfig(rule=default_rule, enabled=True)
        return SNNQLearner(
            observation_dim=observation_dim,
            action_count=action_count,
            snn_config=config.snn,
            plasticity_config=plasticity,
            prediction_config=config.prediction,
            learning_rate=config.learning_rate,
            discount=config.discount,
            epsilon=config.epsilon,
            trainable=False,
            seed=seed,
        )
    raise ValueError(f"Unsupported learner kind: {config.kind!r}")
