"""Unit and integration tests for three-factor reward-modulated STDP (T022)."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from neurogenesis.config import ExperimentConfig, LearnerConfig, PlasticityConfig, SNNConfig
from neurogenesis.experiments import run_experiment
from neurogenesis.learners import (
    PairSTDP,
    RewardModulatedSTDP,
    SNNQLearner,
    build_learner,
    build_plasticity_strategy,
)


def _rstdp_config(**overrides: float | str | bool | None) -> PlasticityConfig:
    defaults: dict[str, object] = {
        "rule": "rstdp",
        "enabled": True,
        "a_plus": 0.1,
        "a_minus": 0.1,
        "tau_plus_ms": 20.0,
        "tau_minus_ms": 20.0,
        "tau_e_ms": 50.0,
        "eligibility_lr": 0.2,
        "modulator_clip": 1.0,
        "modulator_mode": "reward",
        "w_min": -1.5,
        "w_max": 1.5,
    }
    defaults.update(overrides)
    return PlasticityConfig(**defaults)  # type: ignore[arg-type]


def test_rstdp_is_separate_strategy_with_eligibility_trace_decay() -> None:
    stdp = build_plasticity_strategy(1, 1, PlasticityConfig(rule="stdp", enabled=True))
    rstdp = build_plasticity_strategy(1, 1, _rstdp_config())
    assert isinstance(stdp, PairSTDP)
    assert isinstance(rstdp, RewardModulatedSTDP)
    assert not isinstance(rstdp, PairSTDP)
    assert not isinstance(stdp, RewardModulatedSTDP)

    pre = torch.zeros((4, 1), dtype=torch.float32)
    post = torch.zeros((4, 1), dtype=torch.float32)
    pre[0, 0] = 1.0
    post[2, 0] = 1.0
    e0 = float(rstdp.update_eligibility(pre, post, dt_ms=1.0)[0, 0].item())
    assert e0 > 0.0

    # Silent step of 10 ms decays e_ij cleanly by exp(-10 / tau_e_ms).
    silent = torch.zeros((10, 1), dtype=torch.float32)
    e1 = float(rstdp.update_eligibility(silent, silent, dt_ms=1.0)[0, 0].item())
    expected = e0 * math.exp(-10.0 / rstdp.config.tau_e_ms)
    assert math.isclose(e1, expected, rel_tol=1e-6, abs_tol=1e-7)

    rstdp.reset()
    assert float(rstdp.eligibility_trace[0, 0].item()) == 0.0


def test_rstdp_zero_modulator_no_update_and_signed_reward_updates() -> None:
    cfg = _rstdp_config()
    pre = torch.zeros((4, 1), dtype=torch.float32)
    post = torch.zeros((4, 1), dtype=torch.float32)
    pre[0, 0] = 1.0
    post[2, 0] = 1.0

    # Zero modulatory signal accumulates eligibility while leaving weights unchanged.
    strat_zero = RewardModulatedSTDP(1, 1, cfg)
    weight = torch.tensor([[0.25]], dtype=torch.float32)
    delta_norm = strat_zero.apply(weight, pre, post, dt_ms=1.0, modulator=0.0)
    assert delta_norm == 0.0
    assert float(weight[0, 0].item()) == 0.25
    assert float(strat_zero.eligibility_trace[0, 0].item()) > 0.0

    # Positive modulator potentiates (+), negative modulator depresses (-).
    strat_pos = RewardModulatedSTDP(1, 1, cfg)
    w_pos = torch.tensor([[0.25]], dtype=torch.float32)
    strat_pos.apply(w_pos, pre, post, dt_ms=1.0, modulator=0.5)
    assert float(w_pos[0, 0].item()) > 0.25

    strat_neg = RewardModulatedSTDP(1, 1, cfg)
    w_neg = torch.tensor([[0.25]], dtype=torch.float32)
    strat_neg.apply(w_neg, pre, post, dt_ms=1.0, modulator=-0.5)
    assert float(w_neg[0, 0].item()) < 0.25

    # Symmetric modulator clipping caps large positive signals to +modulator_clip.
    strat_large = RewardModulatedSTDP(1, 1, cfg)
    w_large = torch.tensor([[0.25]], dtype=torch.float32)
    strat_clip = RewardModulatedSTDP(1, 1, cfg)
    w_clip = torch.tensor([[0.25]], dtype=torch.float32)
    strat_large.apply(w_large, pre, post, dt_ms=1.0, modulator=50.0)
    strat_clip.apply(w_clip, pre, post, dt_ms=1.0, modulator=cfg.modulator_clip)
    assert torch.equal(w_large, w_clip)


def test_snn_rstdp_learner_zero_reward_serialization_and_repeatability(tmp_path: Path) -> None:
    cfg = LearnerConfig(
        kind="snn_rstdp",
        learning_rate=0.01,
        snn=SNNConfig(hidden_size=12, num_steps=8, dt_ms=1.0),
        plasticity=_rstdp_config(modulator_mode="reward", tau_e_ms=80.0),
    )
    learner = build_learner(cfg, observation_dim=6, action_count=4, seed=29)
    assert isinstance(learner, SNNQLearner)
    assert learner.plasticity_rule == "rstdp"
    assert all(not p.requires_grad for p in learner.network.parameters())

    obs_a = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    obs_b = (0.25, 0.0, 1.0, 0.0, 1.0, 0.0)
    w_before = learner.network.fc_out.weight.clone()
    act0 = learner.act(obs_a)
    learner.observe(obs_a, act0, 0.0, obs_b, False)
    assert torch.equal(w_before, learner.network.fc_out.weight)

    act1 = learner.act(obs_b)
    learner.observe(obs_b, act1, 1.0, obs_a, True)
    assert not torch.equal(w_before, learner.network.fc_out.weight)
    assert all(p.grad is None for p in learner.network.parameters())

    ckpt = learner.save(tmp_path / "rstdp_learner.pt")
    restored = SNNQLearner.load(ckpt)
    assert restored.plasticity_rule == "rstdp"
    assert learner.act(obs_a) == restored.act(obs_a)

    exp_cfg = ExperimentConfig(
        experiment_id="EXP-RSTDP-REPEAT",
        seed=29,
        split="train",
        episodes=5,
        output_dir=str(tmp_path),
        learner=LearnerConfig(
            kind="snn_rstdp",
            learning_rate=0.01,
            snn=SNNConfig(hidden_size=12, num_steps=8, dt_ms=1.0),
            plasticity=_rstdp_config(modulator_mode="rpe", tau_e_ms=80.0),
        ),
    )
    run_a = run_experiment(exp_cfg, run_id="rstdp-a")
    run_b = run_experiment(exp_cfg, run_id="rstdp-b")
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.spike_train_digest == run_b.spike_train_digest
