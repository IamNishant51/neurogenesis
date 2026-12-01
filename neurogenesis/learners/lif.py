"""Explicit-unit Leaky Integrate-and-Fire (LIF) neuron dynamics in PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


class _FastSigmoidSpike(torch.autograd.Function):
    """Heaviside step forward pass with bounded fast-sigmoid surrogate gradient."""

    @staticmethod
    def forward(ctx: Any, membrane_minus_th: Tensor, slope: float = 10.0) -> Tensor:
        ctx.save_for_backward(membrane_minus_th)
        ctx.slope = slope
        return (membrane_minus_th >= 0.0).to(dtype=membrane_minus_th.dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, None]:
        (membrane_minus_th,) = ctx.saved_tensors
        grad_out = grad_outputs[0]
        denom = 1.0 + ctx.slope * torch.abs(membrane_minus_th)
        surrogate = 1.0 / (denom * denom)
        return grad_out * surrogate, None


@dataclass(frozen=True)
class LIFConfig:
    """Physical parameters for current-based LIF dynamics.

    Units:
        tau_m_ms: membrane time constant in milliseconds (ms)
        v_rest_mv: resting membrane potential in millivolts (mV)
        v_th_mv: spike threshold potential in millivolts (mV)
        v_reset_mv: post-spike reset membrane potential in millivolts (mV)
        r_m_mohm: membrane resistance in megaohms (MOhm), so R_m * I[nA] yields mV
        dt_ms: discrete integration time step in milliseconds (ms)
        refractory_ms: absolute refractory hold duration after a spike in milliseconds (ms)
        surrogate_slope: dimensionless fast-sigmoid surrogate slope for autograd
    """

    tau_m_ms: float = 20.0
    v_rest_mv: float = -70.0
    v_th_mv: float = -55.0
    v_reset_mv: float = -75.0
    r_m_mohm: float = 10.0
    dt_ms: float = 1.0
    refractory_ms: float = 2.0
    surrogate_slope: float = 10.0

    def __post_init__(self) -> None:
        if self.tau_m_ms <= 0.0:
            raise ValueError("tau_m_ms must be > 0.")
        if self.r_m_mohm <= 0.0:
            raise ValueError("r_m_mohm must be > 0.")
        if self.dt_ms <= 0.0 or self.dt_ms > self.tau_m_ms:
            raise ValueError(
                "dt_ms must satisfy 0 < dt_ms <= tau_m_ms for Forward Euler stability."
            )
        if self.refractory_ms < 0.0:
            raise ValueError("refractory_ms must be >= 0.")
        if self.v_th_mv <= self.v_rest_mv:
            raise ValueError("v_th_mv must be > v_rest_mv.")
        if self.v_th_mv <= self.v_reset_mv:
            raise ValueError("v_th_mv must be > v_reset_mv.")
        if self.surrogate_slope <= 0.0:
            raise ValueError("surrogate_slope must be > 0.")


class LIFCell(nn.Module):
    """Current-based LIF layer with explicit physical units and discrete Forward Euler step.

    Continuous-time ODE:
        tau_m * dV(t)/dt = -(V(t) - V_rest) + R_m * I(t)

    Discrete Forward Euler update over step dt_ms (with R_m[MOhm] * I[nA] -> mV):
        1. If refractory_remaining_ms > 0:
               refractory_remaining_ms' = max(refractory_remaining_ms - dt_ms, 0)
               V' = V_reset, spike = 0
        2. Otherwise (active membrane update):
               V_cand = V_t + (dt_ms / tau_m_ms) * (-(V_t - V_rest) + R_m * I_t)
               spike = 1.0 if V_cand >= V_th else 0.0
               V' = V_reset if spike == 1.0 else V_cand
               refractory_remaining_ms' = refractory_ms if spike == 1.0 else 0.0

    Constant subthreshold input I approaches steady state V_inf = V_rest + R_m * I.
    """

    membrane_mv: Tensor
    refractory_ms_remaining: Tensor

    def __init__(self, size: int, config: LIFConfig | None = None) -> None:
        super().__init__()
        if size < 1:
            raise ValueError("size must be >= 1.")
        self.size = size
        self.config = config or LIFConfig()
        self.register_buffer(
            "membrane_mv",
            torch.full((1, size), self.config.v_rest_mv, dtype=torch.float32),
        )
        self.register_buffer(
            "refractory_ms_remaining",
            torch.zeros((1, size), dtype=torch.float32),
        )

    def reset_state(self, batch_size: int | None = None) -> None:
        """Reset membrane potential to v_rest_mv and clear refractory timers."""
        b = self.membrane_mv.shape[0] if batch_size is None else batch_size
        if b < 1:
            raise ValueError("batch_size must be >= 1.")
        device = self.membrane_mv.device
        dtype = self.membrane_mv.dtype
        self.membrane_mv = torch.full(
            (b, self.size), self.config.v_rest_mv, dtype=dtype, device=device
        )
        self.refractory_ms_remaining = torch.zeros((b, self.size), dtype=dtype, device=device)

    def step_dynamics(
        self,
        current_na: Tensor,
        membrane_mv: Tensor,
        refractory_ms_remaining: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Advance LIF state by one dt_ms step without mutating module buffers.

        Returns `(spikes, next_membrane_mv, next_refractory_ms_remaining)`.
        """
        if current_na.shape != membrane_mv.shape:
            raise ValueError(
                f"Expected input shape {tuple(membrane_mv.shape)}, got {tuple(current_na.shape)}."
            )
        cfg = self.config
        alpha = cfg.dt_ms / cfg.tau_m_ms
        in_refractory = refractory_ms_remaining > 0.0

        v_cand = membrane_mv + alpha * (-(membrane_mv - cfg.v_rest_mv) + cfg.r_m_mohm * current_na)
        spikes_raw = _FastSigmoidSpike.apply(v_cand - cfg.v_th_mv, cfg.surrogate_slope)
        assert isinstance(spikes_raw, Tensor)
        spikes = torch.where(in_refractory, torch.zeros_like(spikes_raw), spikes_raw)

        reset_mask = in_refractory | (spikes > 0.0)
        next_membrane = torch.where(reset_mask, torch.full_like(v_cand, cfg.v_reset_mv), v_cand)

        decremented_ref = torch.clamp(refractory_ms_remaining - cfg.dt_ms, min=0.0)
        new_ref = torch.where(
            spikes > 0.0,
            torch.full_like(refractory_ms_remaining, cfg.refractory_ms),
            torch.zeros_like(refractory_ms_remaining),
        )
        next_ref = torch.where(in_refractory, decremented_ref, new_ref)
        return spikes, next_membrane, next_ref

    def forward(self, current_na: Tensor) -> tuple[Tensor, Tensor]:
        """Apply one stateful LIF step given current `current_na` in nanoamperes (nA).

        Accepts shape `(size,)` or `(batch, size)` and returns `(spikes, membrane_mv)`
        matching the input shape.
        """
        squeeze = current_na.ndim == 1
        inp = current_na.unsqueeze(0) if squeeze else current_na
        if inp.ndim != 2 or inp.shape[1] != self.size:
            raise ValueError(f"Expected shape (batch, {self.size}) or ({self.size},).")
        if inp.shape[0] != self.membrane_mv.shape[0]:
            self.reset_state(batch_size=inp.shape[0])

        spikes, next_membrane, next_ref = self.step_dynamics(
            inp, self.membrane_mv, self.refractory_ms_remaining
        )
        self.membrane_mv = next_membrane.detach()
        self.refractory_ms_remaining = next_ref.detach()
        if squeeze:
            return spikes.squeeze(0), next_membrane.squeeze(0)
        return spikes, next_membrane
