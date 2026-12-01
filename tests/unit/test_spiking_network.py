"""Unit tests for SpikingPolicyNetwork, reset, serialization, and SNNQLearner (T011)."""

from __future__ import annotations

from pathlib import Path

import torch

from neurogenesis.config import LearnerConfig, SNNConfig
from neurogenesis.learners import SNNQLearner, SpikingPolicyNetwork, build_learner


def test_spiking_network_shapes_and_full_state_reset() -> None:
    cfg = SNNConfig(hidden_size=16, num_steps=6, dt_ms=1.0)
    net = SpikingPolicyNetwork(input_dim=6, output_dim=4, config=cfg, seed=11)
    obs = torch.tensor([0.2, 0.4, 1.0, 0.0, 0.0, 1.0], dtype=torch.float32)

    out_initial = net(obs)
    assert out_initial.readout.shape == (4,)
    assert out_initial.spikes.shape == (6, 1, 16)
    assert out_initial.membranes_mv.shape == (6, 1, 16)
    assert not torch.allclose(net.lif.membrane_mv, torch.full((1, 16), cfg.v_rest_mv))

    # Advance a second step to verify stateful progression differs from reset state.
    out_second = net(obs)
    assert not torch.equal(out_initial.membranes_mv, out_second.membranes_mv)

    # Full state reset restores rest membrane, zero refractory, and identical next step.
    net.reset_state(batch_size=1)
    assert torch.equal(net.lif.membrane_mv, torch.full((1, 16), cfg.v_rest_mv))
    assert torch.equal(net.lif.refractory_ms_remaining, torch.zeros((1, 16)))

    out_after_reset = net(obs)
    assert torch.equal(out_after_reset.spikes, out_initial.spikes)
    assert torch.equal(out_after_reset.membranes_mv, out_initial.membranes_mv)
    assert torch.equal(out_after_reset.readout, out_initial.readout)


def test_spiking_network_save_load_round_trip_identical_state_and_output(tmp_path: Path) -> None:
    cfg = SNNConfig(hidden_size=12, num_steps=5, dt_ms=1.0, refractory_ms=2.0)
    net = SpikingPolicyNetwork(input_dim=6, output_dim=4, config=cfg, seed=21)

    obs_warmup = torch.tensor([0.8, 0.6, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    net(obs_warmup)
    net(obs_warmup)

    ckpt = net.save(tmp_path / "checkpoints" / "snn.pt")
    loaded = SpikingPolicyNetwork.load(ckpt)

    assert torch.equal(net.lif.membrane_mv, loaded.lif.membrane_mv)
    assert torch.equal(net.lif.refractory_ms_remaining, loaded.lif.refractory_ms_remaining)
    for (name_a, param_a), (name_b, param_b) in zip(
        net.state_dict().items(), loaded.state_dict().items(), strict=True
    ):
        assert name_a == name_b
        assert torch.equal(param_a, param_b)

    obs_next = torch.tensor([0.25, 0.75, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    res_orig = net(obs_next)
    res_loaded = loaded(obs_next)

    assert torch.equal(res_orig.spikes, res_loaded.spikes)
    assert torch.equal(res_orig.membranes_mv, res_loaded.membranes_mv)
    assert torch.equal(res_orig.readout, res_loaded.readout)
    assert torch.equal(net.lif.membrane_mv, loaded.lif.membrane_mv)
    assert torch.equal(net.lif.refractory_ms_remaining, loaded.lif.refractory_ms_remaining)


def test_snn_q_learner_round_trip_and_fixed_vs_surrogate_modes(tmp_path: Path) -> None:
    obs_a = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    obs_b = (0.25, 0.0, 1.0, 0.0, 1.0, 0.0)

    fixed = build_learner(
        LearnerConfig(kind="snn_fixed", learning_rate=0.05),
        observation_dim=6,
        action_count=4,
        seed=7,
    )
    assert isinstance(fixed, SNNQLearner)
    w_before = fixed.network.fc_out.weight.clone()
    a0 = fixed.act(obs_a)
    fixed.observe(obs_a, a0, 1.0, obs_b, False)
    assert torch.equal(w_before, fixed.network.fc_out.weight)

    surrogate = SNNQLearner(
        observation_dim=6,
        action_count=4,
        snn_config=SNNConfig(hidden_size=16, num_steps=6),
        learning_rate=0.05,
        trainable=True,
        seed=7,
    )
    act1 = surrogate.act(obs_a)
    surrogate.observe(obs_a, act1, 1.0, obs_b, True)
    assert not torch.equal(w_before, surrogate.network.fc_out.weight)

    path = surrogate.save(tmp_path / "learner.pt")
    restored = SNNQLearner.load(path)
    assert surrogate.act(obs_b) == restored.act(obs_b)
    assert torch.equal(surrogate.network.lif.membrane_mv, restored.network.lif.membrane_mv)
    td_a = surrogate.observe(obs_b, 1, -0.02, obs_a, False)
    td_b = restored.observe(obs_b, 1, -0.02, obs_a, False)
    assert td_a == td_b
