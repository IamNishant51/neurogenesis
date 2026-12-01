"""Unit and timing tests for pair-based STDP (`LEARNING_RULES.md` §2, T021)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from neurogenesis.config import ExperimentConfig, LearnerConfig, PlasticityConfig, SNNConfig
from neurogenesis.experiments import run_experiment
from neurogenesis.learners import PairSTDP, SNNQLearner, build_learner


def _pair_config(**overrides: float | str | bool | None) -> PlasticityConfig:
    defaults: dict[str, object] = {
        "rule": "stdp",
        "enabled": True,
        "a_plus": 0.02,
        "a_minus": 0.025,
        "tau_plus_ms": 20.0,
        "tau_minus_ms": 25.0,
        "w_min": -0.5,
        "w_max": 0.5,
    }
    defaults.update(overrides)
    return PlasticityConfig(**defaults)  # type: ignore[arg-type]


def test_pair_stdp_pre_before_post_and_post_before_pre_exact_exponential_window() -> None:
    cfg = _pair_config()
    dt_ms = 1.0

    # Pre fires at t=1 ms, post fires at t=4 ms => dt = +3 ms => +A_+ * exp(-3 / 20).
    pre_pos = torch.zeros((6, 1), dtype=torch.float32)
    post_pos = torch.zeros((6, 1), dtype=torch.float32)
    pre_pos[1, 0] = 1.0
    post_pos[4, 0] = 1.0
    stdp_pos = PairSTDP(pre_dim=1, post_dim=1, config=cfg)
    dw_pos = float(stdp_pos.compute_delta(pre_pos, post_pos, dt_ms=dt_ms)[0, 0].item())
    expected_pos = cfg.a_plus * math.exp(-3.0 / cfg.tau_plus_ms)
    assert dw_pos > 0.0
    assert math.isclose(dw_pos, expected_pos, rel_tol=1e-6, abs_tol=1e-7)

    # Post fires at t=1 ms, pre fires at t=4 ms => dt = -3 ms => -A_- * exp(-3 / 25).
    pre_neg = torch.zeros((6, 1), dtype=torch.float32)
    post_neg = torch.zeros((6, 1), dtype=torch.float32)
    post_neg[1, 0] = 1.0
    pre_neg[4, 0] = 1.0
    stdp_neg = PairSTDP(pre_dim=1, post_dim=1, config=cfg)
    dw_neg = float(stdp_neg.compute_delta(pre_neg, post_neg, dt_ms=dt_ms)[0, 0].item())
    expected_neg = -cfg.a_minus * math.exp(-3.0 / cfg.tau_minus_ms)
    assert dw_neg < 0.0
    assert math.isclose(dw_neg, expected_neg, rel_tol=1e-6, abs_tol=1e-7)

    # Simultaneous zero-lag spikes on fresh traces yield zero coincidence change.
    sim = torch.zeros((3, 1), dtype=torch.float32)
    sim[1, 0] = 1.0
    stdp_zero = PairSTDP(pre_dim=1, post_dim=1, config=cfg)
    assert float(stdp_zero.compute_delta(sim, sim, dt_ms=dt_ms)[0, 0].item()) == 0.0


def test_pair_stdp_large_dt_near_zero_and_reset_reproducibility() -> None:
    cfg = _pair_config(tau_plus_ms=10.0, tau_minus_ms=10.0)
    pre = torch.zeros((502, 1), dtype=torch.float32)
    post = torch.zeros((502, 1), dtype=torch.float32)
    pre[0, 0] = 1.0
    post[500, 0] = 1.0  # |dt| = 500 ms = 50 * tau_+

    stdp = PairSTDP(pre_dim=1, post_dim=1, config=cfg)
    dw_large_dt = abs(float(stdp.compute_delta(pre, post, dt_ms=1.0)[0, 0].item()))
    assert dw_large_dt < 1e-10

    # Reset zeroes lingering traces so repeated short pairs reproduce identical updates.
    short_pre = torch.zeros((4, 1), dtype=torch.float32)
    short_post = torch.zeros((4, 1), dtype=torch.float32)
    short_pre[0, 0] = 1.0
    short_post[2, 0] = 1.0

    stdp.reset()
    first = stdp.compute_delta(short_pre, short_post, dt_ms=1.0)
    stdp.reset()
    second = stdp.compute_delta(short_pre, short_post, dt_ms=1.0)
    assert torch.equal(first, second)


def test_pair_stdp_respects_weight_bounds_and_row_norm_under_repeated_pairing() -> None:
    cfg = _pair_config(a_plus=0.2, a_minus=0.2, w_min=-0.4, w_max=0.4, row_l2_max=0.5)
    stdp = PairSTDP(pre_dim=2, post_dim=1, config=cfg)
    weight = torch.zeros((1, 2), dtype=torch.float32)

    pre_ltp = torch.zeros((3, 2), dtype=torch.float32)
    post_ltp = torch.zeros((3, 1), dtype=torch.float32)
    pre_ltp[0, :] = 1.0
    post_ltp[1, 0] = 1.0
    for _ in range(25):
        stdp.reset()
        stdp.apply(weight, pre_ltp, post_ltp, dt_ms=1.0)
        assert float(weight.max().item()) <= cfg.w_max + 1e-6
        assert float(weight.min().item()) >= cfg.w_min - 1e-6
        assert float(torch.linalg.vector_norm(weight).item()) <= 0.5 + 1e-6

    pre_ltd = torch.zeros((3, 2), dtype=torch.float32)
    post_ltd = torch.zeros((3, 1), dtype=torch.float32)
    post_ltd[0, 0] = 1.0
    pre_ltd[1, :] = 1.0
    for _ in range(40):
        stdp.reset()
        stdp.apply(weight, pre_ltd, post_ltd, dt_ms=1.0)
        assert float(weight.min().item()) >= cfg.w_min - 1e-6
        assert float(weight.max().item()) <= cfg.w_max + 1e-6
        assert float(torch.linalg.vector_norm(weight).item()) <= 0.5 + 1e-6


def test_snn_stdp_learner_local_updates_round_trip_and_repeatability(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="trainable=False"):
        SNNQLearner(
            observation_dim=6,
            action_count=4,
            plasticity_config=_pair_config(),
            trainable=True,
        )

    learner_cfg = LearnerConfig(
        kind="snn_stdp",
        learning_rate=0.01,
        snn=SNNConfig(hidden_size=12, num_steps=8, dt_ms=1.0),
        plasticity=_pair_config(a_plus=0.01, a_minus=0.0105, w_min=-2.0, w_max=2.0),
    )
    learner = build_learner(learner_cfg, observation_dim=6, action_count=4, seed=42)
    assert isinstance(learner, SNNQLearner)
    assert learner.plasticity_rule == "stdp"
    assert learner.is_plastic is True
    assert all(not p.requires_grad for p in learner.network.parameters())

    obs_a = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    obs_b = (0.25, 0.0, 1.0, 0.0, 1.0, 0.0)
    w_before = learner.network.fc_in.weight.clone()
    action = learner.act(obs_a)
    learner.observe(obs_a, action, -0.02, obs_b, False)
    assert all(p.grad is None for p in learner.network.parameters())
    assert not torch.equal(w_before, learner.network.fc_in.weight)

    ckpt = learner.save(tmp_path / "stdp_learner.pt")
    restored = SNNQLearner.load(ckpt)
    assert restored.plasticity_rule == "stdp"
    assert learner.act(obs_b) == restored.act(obs_b)

    exp_cfg = ExperimentConfig(
        experiment_id="EXP-STDP-REPEAT",
        seed=17,
        split="train",
        episodes=5,
        output_dir=str(tmp_path),
        learner=learner_cfg,
    )
    run_a = run_experiment(exp_cfg, run_id="stdp-a")
    run_b = run_experiment(exp_cfg, run_id="stdp-b")
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.spike_train_digest == run_b.spike_train_digest
    diag_a = json.loads((run_a.artifact_dir / "neural_diagnostics.json").read_text("utf-8"))
    diag_b = json.loads((run_b.artifact_dir / "neural_diagnostics.json").read_text("utf-8"))
    assert diag_a["weights"] == diag_b["weights"]
    assert diag_a["activity_summary"] == diag_b["activity_summary"]
    assert diag_a["membrane_mv"] == diag_b["membrane_mv"]
    assert (run_a.artifact_dir / "neural_diagnostics_per_episode.csv").read_text("utf-8") == (
        run_b.artifact_dir / "neural_diagnostics_per_episode.csv"
    ).read_text("utf-8")
