"""Unit tests for deterministic GridWorld and M0 baseline learners."""

from __future__ import annotations

import math

import pytest

from neurogenesis.config import EnvironmentConfig, LearnerConfig
from neurogenesis.environments import GridWorld
from neurogenesis.learners import build_learner


def test_gridworld_boundaries_obstacles_and_goal() -> None:
    cfg = EnvironmentConfig(
        width=3, height=3, max_steps=10, start=(0, 0), goal=(2, 2), obstacles=((1, 0),)
    )
    env = GridWorld(cfg, seed=0)
    obs = env.reset(seed=0)
    assert len(obs) == env.observation_dim == 6
    # From (0, 0): UP and LEFT hit walls, RIGHT hits obstacle (1, 0)
    assert obs == (0.0, 0.0, 1.0, 1.0, 0.0, 1.0)

    # Attempting blocked move keeps agent at (0, 0)
    blocked = env.step(1)
    assert env.position == (0, 0)
    assert blocked.reward == cfg.step_penalty
    assert not blocked.terminated

    # Optimal path around obstacle: DOWN, DOWN, RIGHT, RIGHT -> (2, 2)
    for action in (2, 2, 1):
        res = env.step(action)
        assert not res.terminated
    goal_res = env.step(1)
    assert env.position == (2, 2)
    assert goal_res.terminated
    assert not goal_res.truncated
    assert goal_res.reward == cfg.goal_reward

    with pytest.raises(RuntimeError, match="reset"):
        env.step(0)


def test_gridworld_truncation_and_action_validation() -> None:
    cfg = EnvironmentConfig(width=3, height=3, max_steps=2, start=(0, 0), goal=(2, 2), obstacles=())
    env = GridWorld(cfg)
    env.reset()
    with pytest.raises(TypeError):
        env.step(True)
    with pytest.raises(ValueError):
        env.step(99)
    assert not env.step(0).truncated
    last = env.step(0)
    assert last.truncated
    assert not last.terminated


@pytest.mark.parametrize("kind", ["random", "tabular_q", "linear_rate"])
def test_baseline_learners_act_and_update(kind: str) -> None:
    env = GridWorld()
    obs = env.reset(seed=5)
    learner = build_learner(
        LearnerConfig(kind=kind),  # type: ignore[arg-type]
        observation_dim=env.observation_dim,
        action_count=env.action_count,
        seed=5,
    )
    learner.reset_episode()
    action = learner.act(obs)
    assert 0 <= action < env.action_count
    step = env.step(action)
    td_err = learner.observe(obs, action, step.reward, step.observation, step.terminated)
    assert math.isfinite(td_err)
    assert td_err >= 0.0
