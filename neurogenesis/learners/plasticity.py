"""Local synaptic plasticity rules with explicit physical time constants (M2)."""

from __future__ import annotations

import math
from typing import Any, Protocol

import torch
from torch import Tensor

from neurogenesis.config.schema import PlasticityConfig


class LocalPlasticityStrategy(Protocol):
    """Protocol for local non-backpropagation synaptic plasticity modules."""

    @property
    def rule_name(self) -> str:
        """Identifier of the plasticity strategy."""

    def reset(self) -> None:
        """Reset ephemeral intra-episode plasticity traces."""

    def state_dict(self) -> dict[str, Any]:
        """Serialize tensor state using torch/JSON-safe primitives for weights_only load."""

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore serialized trace state."""


def encode_rate_spikes(
    features: Tensor,
    num_steps: int,
    *,
    initial_phase: float = 0.5,
) -> Tensor:
    """Deterministically convert non-negative features in [0, 1] into binary spikes.

    Uses a deterministic sigma-delta phase accumulator across `num_steps` ticks
    without random sampling: `phase = phase + clamp(features, 0, 1)`; emit spike `1.0`
    when `phase >= 1.0` and subtract `1.0`.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1.")
    vec = features.detach().to(dtype=torch.float32)
    if vec.ndim == 1:
        vec = vec.unsqueeze(0)
    rates = torch.clamp(vec, min=0.0, max=1.0)
    phase = torch.full_like(rates, float(initial_phase))
    steps: list[Tensor] = []
    for _ in range(num_steps):
        phase = phase + rates
        spikes = (phase >= 1.0).to(dtype=torch.float32)
        phase = phase - spikes
        steps.append(spikes)
    return torch.stack(steps, dim=0)


class PairSTDP:
    """Pair-based additive Spike-Timing-Dependent Plasticity (`LEARNING_RULES.md` §2).

    Discrete exponential-trace realization of:
        dt = t_post - t_pre
        Delta w = +A_+ * exp(-dt / tau_+)   for dt > 0 (pre before post: potentiation)
        Delta w = -A_- * exp( dt / tau_-)   for dt < 0 (post before pre: depression)
        Delta w = 0                         for dt = 0 (same-tick coincidence)

    At each tick `dt_ms` (> 0):
        1. Decay prior traces: x *= exp(-dt_ms / tau_+), y *= exp(-dt_ms / tau_-).
        2. Accumulate pair coincidence before adding current-tick spikes:
           dW += A_+ * outer(post[t], x) - A_- * outer(y, pre[t]).
        3. Increment traces with current-tick spikes: x += pre[t], y += post[t].

    Updated weights are clamped to `[w_min, w_max]` after applying optional per-row
    L2 norm clipping (`row_l2_max`). Note that clipping modifies dynamics at bounds.
    """

    def __init__(self, pre_dim: int, post_dim: int, config: PlasticityConfig) -> None:
        if pre_dim < 1 or post_dim < 1:
            raise ValueError("pre_dim and post_dim must be >= 1.")
        if config.rule != "stdp":
            raise ValueError(f"PairSTDP requires config.rule='stdp', got {config.rule!r}.")
        self.pre_dim = pre_dim
        self.post_dim = post_dim
        self.config = config
        self.pre_trace = torch.zeros(pre_dim, dtype=torch.float32)
        self.post_trace = torch.zeros(post_dim, dtype=torch.float32)

    @property
    def rule_name(self) -> str:
        return "stdp"

    def reset(self) -> None:
        """Zero pre- and post-synaptic eligibility traces."""
        self.pre_trace.zero_()
        self.post_trace.zero_()

    def compute_delta(self, pre_spikes: Tensor, post_spikes: Tensor, dt_ms: float) -> Tensor:
        """Advance pair traces across spike trains and return weight delta `(post_dim, pre_dim)`."""
        if dt_ms <= 0.0:
            raise ValueError("dt_ms must be > 0.")
        pre = pre_spikes.detach().to(dtype=torch.float32)
        post = post_spikes.detach().to(dtype=torch.float32)
        if pre.ndim == 3:
            if pre.shape[1] != 1:
                raise ValueError(f"PairSTDP expects batch_size=1, got shape {tuple(pre.shape)}.")
            pre = pre.squeeze(1)
        if post.ndim == 3:
            if post.shape[1] != 1:
                raise ValueError(f"PairSTDP expects batch_size=1, got shape {tuple(post.shape)}.")
            post = post.squeeze(1)
        if pre.ndim != 2 or post.ndim != 2:
            raise ValueError(
                "Spike trains must have shape (num_steps, dim) or (num_steps, 1, dim)."
            )
        if pre.shape[0] != post.shape[0]:
            raise ValueError("pre_spikes and post_spikes must have identical num_steps.")
        if pre.shape[1] != self.pre_dim or post.shape[1] != self.post_dim:
            raise ValueError(
                f"Expected dims ({self.pre_dim}, {self.post_dim}), "
                f"got ({pre.shape[1]}, {post.shape[1]})."
            )

        decay_plus = math.exp(-dt_ms / self.config.tau_plus_ms)
        decay_minus = math.exp(-dt_ms / self.config.tau_minus_ms)
        delta_w = torch.zeros((self.post_dim, self.pre_dim), dtype=torch.float32)

        for t in range(pre.shape[0]):
            self.pre_trace.mul_(decay_plus)
            self.post_trace.mul_(decay_minus)
            pre_t = pre[t]
            post_t = post[t]
            # Compute coincident pair updates prior to current-tick trace injection so dt=0 -> 0.
            delta_w.add_(torch.outer(post_t, self.pre_trace), alpha=self.config.a_plus)
            delta_w.add_(torch.outer(self.post_trace, pre_t), alpha=-self.config.a_minus)
            self.pre_trace.add_(pre_t)
            self.post_trace.add_(post_t)

        return delta_w

    def apply(
        self,
        weight: Tensor,
        pre_spikes: Tensor,
        post_spikes: Tensor,
        dt_ms: float,
    ) -> float:
        """Apply bounded pair-based STDP in-place to `weight` and return L2 delta norm."""
        delta_w = self.compute_delta(pre_spikes, post_spikes, dt_ms)
        with torch.no_grad():
            before = weight.detach().clone()
            updated = before + delta_w
            if self.config.row_l2_max is not None:
                norms = torch.linalg.vector_norm(updated, dim=1, keepdim=True)
                scale = torch.clamp(self.config.row_l2_max / norms.clamp(min=1e-12), max=1.0)
                updated = updated * scale
            updated = torch.clamp(updated, min=self.config.w_min, max=self.config.w_max)
            weight.copy_(updated)
            return float(torch.linalg.vector_norm(weight - before).item())

    def state_dict(self) -> dict[str, Any]:
        return {
            "pre_trace": self.pre_trace.detach().clone(),
            "post_trace": self.post_trace.detach().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pre_trace.copy_(state["pre_trace"])
        self.post_trace.copy_(state["post_trace"])
