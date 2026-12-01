"""Unit tests for explicit-unit LIF cell dynamics (T010)."""

from __future__ import annotations

import math

import pytest
import torch

from neurogenesis.learners.lif import LIFCell, LIFConfig


def test_lif_no_input_decay_matches_euler_formula() -> None:
    cfg = LIFConfig(
        tau_m_ms=20.0,
        v_rest_mv=-70.0,
        v_th_mv=-55.0,
        v_reset_mv=-75.0,
        r_m_mohm=10.0,
        dt_ms=1.0,
        refractory_ms=0.0,
    )
    cell = LIFCell(size=2, config=cfg)
    v0 = -60.0
    cell.membrane_mv.fill_(v0)
    zero_current = torch.zeros(2)

    alpha = cfg.dt_ms / cfg.tau_m_ms
    prev_v = v0
    for step_idx in range(1, 11):
        spikes, v_out = cell(zero_current)
        expected = cfg.v_rest_mv + (v0 - cfg.v_rest_mv) * ((1.0 - alpha) ** step_idx)
        assert torch.all(spikes == 0.0)
        assert float(v_out[0]) == pytest.approx(expected, abs=1e-5)
        assert float(v_out[0]) < prev_v
        prev_v = float(v_out[0])


def test_lif_constant_subthreshold_input_approaches_steady_state() -> None:
    cfg = LIFConfig(tau_m_ms=10.0, v_rest_mv=-70.0, v_th_mv=-55.0, r_m_mohm=10.0, dt_ms=1.0)
    cell = LIFCell(size=1, config=cfg)
    current = torch.tensor([1.0])  # steady state = -70 + 10 * 1.0 = -60 mV < -55 mV

    for _ in range(120):
        spikes, _ = cell(current)
        assert float(spikes[0]) == 0.0

    expected_steady = cfg.v_rest_mv + cfg.r_m_mohm * 1.0
    assert float(cell.membrane_mv[0, 0]) == pytest.approx(expected_steady, abs=1e-4)


def test_lif_spike_emission_reset_and_refractory_period() -> None:
    cfg = LIFConfig(
        tau_m_ms=10.0,
        v_rest_mv=-70.0,
        v_th_mv=-55.0,
        v_reset_mv=-75.0,
        r_m_mohm=10.0,
        dt_ms=1.0,
        refractory_ms=2.0,
    )
    cell = LIFCell(size=1, config=cfg)
    # After 1 step from -70: V_cand = -70 + 0.1 * (0 + 10 * 16.0) = -54.0 >= -55.0 -> spike!
    current = torch.tensor([16.0])

    s1, v1 = cell(current)
    assert float(s1[0]) == 1.0
    assert float(v1[0]) == pytest.approx(cfg.v_reset_mv)
    assert float(cell.refractory_ms_remaining[0, 0]) == pytest.approx(2.0)

    # Next two ticks (2.0 ms / 1.0 ms = 2 ticks) stay held at V_reset with 0 spikes
    for _ in range(2):
        s_ref, v_ref = cell(current)
        assert float(s_ref[0]) == 0.0
        assert float(v_ref[0]) == pytest.approx(cfg.v_reset_mv)

    # Tick after refractory expires integrates again from -75 toward spike
    s4, v4 = cell(current)
    # V_cand = -75 + 0.1 * (5 + 160) = -58.5 < -55 -> no spike yet
    assert float(s4[0]) == 0.0
    assert float(v4[0]) == pytest.approx(-58.5, abs=1e-5)


def test_lif_dt_sensitivity() -> None:
    tau = 10.0
    current_val = 1.2
    total_ms = 4.0
    continuous_v = -70.0 + (10.0 * current_val) * (1.0 - math.exp(-total_ms / tau))

    def integrate_for_dt(dt_ms: float) -> float:
        cfg = LIFConfig(tau_m_ms=tau, dt_ms=dt_ms, refractory_ms=0.0)
        cell = LIFCell(size=1, config=cfg)
        steps = int(round(total_ms / dt_ms))
        inp = torch.tensor([current_val])
        for _ in range(steps):
            _, v = cell(inp)
        return float(v[0])

    v_fine = integrate_for_dt(0.5)
    v_coarse = integrate_for_dt(2.0)
    assert abs(v_fine - v_coarse) > 0.1
    assert abs(v_fine - continuous_v) < abs(v_coarse - continuous_v)


def test_lif_validation_and_surrogate_gradient() -> None:
    with pytest.raises(ValueError, match="dt_ms"):
        LIFConfig(tau_m_ms=10.0, dt_ms=15.0)
    with pytest.raises(ValueError, match="v_th_mv"):
        LIFConfig(v_rest_mv=-70.0, v_th_mv=-72.0)

    cell = LIFCell(size=2, config=LIFConfig(dt_ms=1.0, tau_m_ms=10.0))
    inp = torch.tensor([[16.0, 0.0]], requires_grad=True)
    spikes, _ = cell(inp)
    spikes.sum().backward()
    assert inp.grad is not None
    assert float(inp.grad[0, 0]) > 0.0
