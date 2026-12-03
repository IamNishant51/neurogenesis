"""Minimal M0 baseline policies: random, tabular Q-learning, and linear rate baseline."""

from __future__ import annotations

import math
import random
from typing import Protocol

from neurogenesis.config.schema import (
    LearnerConfig,
    PlasticityConfig,
    PlasticityRule,
    TaskContextConfig,
)
from neurogenesis.learners.exploration import epsilon_greedy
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


_epsilon_greedy = epsilon_greedy


def encode_task_onehot(task_index: int, num_tasks: int) -> tuple[float, ...]:
    """Encode an opaque integer task index as a deterministic one-hot context tuple."""
    if num_tasks < 1:
        raise ValueError("num_tasks must be >= 1.")
    if not (0 <= task_index < num_tasks):
        raise ValueError(f"task_index {task_index} is outside [0, {num_tasks}).")
    return tuple(1.0 if idx == task_index else 0.0 for idx in range(num_tasks))


def augment_observation_with_task(
    observation: Observation,
    context: TaskContextConfig | None,
    task_index: int | None,
) -> Observation:
    """Append opaque task one-hot bits when context.mode == 'onehot_input'."""
    if context is None or context.mode != "onehot_input":
        return observation
    if task_index is None:
        raise ValueError("task_index is required when TaskContextConfig.mode == 'onehot_input'.")
    return (*observation, *encode_task_onehot(task_index, context.num_tasks))


def count_learner_parameters(learner: Policy) -> int:
    """Return total active trainable/stored scalar parameters for parameter-budget logging."""
    if isinstance(learner, SNNQLearner):
        return int(learner.weight_diagnostics()["parameter_count"])
    if isinstance(learner, LinearRateLearner):
        return learner.parameter_count
    if isinstance(learner, TabularQLearner):
        return sum(len(row) for row in learner._q_table.values())
    return 0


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
        num_heads: int = 1,
        target_sync_steps: int = 0,
        seed: int = 0,
    ) -> None:
        if observation_dim < 1 or action_count < 1:
            raise ValueError("observation_dim and action_count must be >= 1.")
        if num_heads < 1:
            raise ValueError("num_heads must be >= 1.")
        if (
            isinstance(target_sync_steps, bool)
            or not isinstance(target_sync_steps, int)
            or target_sync_steps < 0
        ):
            raise ValueError("target_sync_steps must be an integer >= 0.")
        self.observation_dim = observation_dim
        self.action_count = action_count
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.num_heads = num_heads
        self.target_sync_steps = target_sync_steps
        self._active_task_index = 0
        self._td_update_count = 0
        self._target_sync_count = 0
        self._rng = random.Random(seed)
        self._head_weights: list[list[list[float]]] = [
            [
                [self._rng.uniform(-0.05, 0.05) for _ in range(observation_dim + 1)]
                for _ in range(action_count)
            ]
            for _ in range(num_heads)
        ]
        self._target_head_weights: list[list[list[float]]] | None = (
            [[list(row) for row in head] for head in self._head_weights]
            if target_sync_steps > 0
            else None
        )

    @property
    def _weights(self) -> list[list[float]]:
        return self._head_weights[0]

    @_weights.setter
    def _weights(self, value: list[list[float]]) -> None:
        self._head_weights[0] = value

    @property
    def parameter_count(self) -> int:
        """Total scalar weight entries across all allocated linear heads."""
        return sum(len(row) for head in self._head_weights for row in head)

    @property
    def target_shadow_parameter_count(self) -> int:
        """Non-trainable frozen target snapshot weight count (0 when disabled)."""
        if self._target_head_weights is None:
            return 0
        return sum(len(row) for head in self._target_head_weights for row in head)

    @property
    def target_sync_count(self) -> int:
        """Number of completed hard target weight copies."""
        return self._target_sync_count

    def sync_target(self) -> None:
        """Hard-copy live head weights into the frozen target snapshot."""
        if self._target_head_weights is None:
            return
        for target_head, live_head in zip(
            self._target_head_weights, self._head_weights, strict=True
        ):
            for target_row, live_row in zip(target_head, live_head, strict=True):
                target_row[:] = live_row
        self._target_sync_count += 1

    def set_task_context(self, task_index: int) -> None:
        """Select active task readout head by opaque integer index."""
        if not (0 <= task_index < self.num_heads):
            raise ValueError(f"task_index {task_index} is outside [0, {self.num_heads}).")
        self._active_task_index = task_index

    def _head_for(self, task_index: int | None, *, use_target: bool = False) -> list[list[float]]:
        idx = self._active_task_index if task_index is None else task_index
        if not (0 <= idx < self.num_heads):
            raise ValueError(f"task_index {idx} is outside [0, {self.num_heads}).")
        heads = (
            self._target_head_weights
            if use_target and self._target_head_weights is not None
            else self._head_weights
        )
        return heads[idx]

    def _features(self, observation: Observation) -> tuple[float, ...]:
        if len(observation) != self.observation_dim:
            raise ValueError(
                f"Expected observation_dim={self.observation_dim}, got {len(observation)}."
            )
        return (1.0, *observation)

    def _q_values(
        self,
        features: tuple[float, ...],
        *,
        task_index: int | None = None,
        use_target: bool = False,
    ) -> list[float]:
        values: list[float] = []
        for w in self._head_for(task_index, use_target=use_target):
            dot = sum(wi * xi for wi, xi in zip(w, features, strict=True))
            values.append(math.tanh(dot))
        return values

    def reset_episode(self) -> None:
        return None

    def act(self, observation: Observation, *, task_index: int | None = None) -> int:
        features = self._features(observation)
        return _epsilon_greedy(
            self._q_values(features, task_index=task_index), self.epsilon, self._rng
        )

    def observe(
        self,
        observation: Observation,
        action: int,
        reward: float,
        next_observation: Observation,
        terminated: bool,
        *,
        task_index: int | None = None,
    ) -> float:
        features = self._features(observation)
        q_cur = self._q_values(features, task_index=task_index)[action]
        next_max = (
            0.0
            if terminated
            else max(
                self._q_values(
                    self._features(next_observation),
                    task_index=task_index,
                    use_target=True,
                )
            )
        )
        target = reward + self.discount * next_max
        td_error = target - q_cur
        grad_scale = 1.0 - q_cur * q_cur  # derivative of tanh
        step = self.learning_rate * td_error * grad_scale
        w_a = self._head_for(task_index)[action]
        for idx, xi in enumerate(features):
            w_a[idx] = max(-10.0, min(10.0, w_a[idx] + step * xi))
        self._td_update_count += 1
        if self.target_sync_steps > 0 and self._td_update_count % self.target_sync_steps == 0:
            self.sync_target()
        return abs(td_error)


def build_learner(
    config: LearnerConfig,
    *,
    observation_dim: int,
    action_count: int,
    seed: int,
) -> Policy:
    """Instantiate a configured M0 baseline policy."""
    num_heads = (
        config.context.num_tasks
        if config.context is not None and config.context.mode == "task_head"
        else 1
    )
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
            num_heads=num_heads,
            target_sync_steps=config.target_sync_steps,
            seed=seed,
        )
    if config.kind in ("snn_fixed", "snn_surrogate"):
        return SNNQLearner(
            observation_dim=observation_dim,
            action_count=action_count,
            snn_config=config.snn,
            plasticity_config=config.plasticity,
            prediction_config=config.prediction,
            exploration_config=config.exploration,
            learning_rate=config.learning_rate,
            discount=config.discount,
            epsilon=config.epsilon,
            trainable=(config.kind == "snn_surrogate"),
            num_heads=num_heads,
            target_sync_steps=config.target_sync_steps if config.kind == "snn_surrogate" else 0,
            trunk_lr_scale=config.trunk_lr_scale if config.kind == "snn_surrogate" else 1.0,
            post_phase0_trunk_lr_scale=(
                config.post_phase0_trunk_lr_scale if config.kind == "snn_surrogate" else 1.0
            ),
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
            exploration_config=config.exploration,
            learning_rate=config.learning_rate,
            discount=config.discount,
            epsilon=config.epsilon,
            trainable=False,
            seed=seed,
        )
    raise ValueError(f"Unsupported learner kind: {config.kind!r}")
