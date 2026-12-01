"""Local synaptic plasticity rules with explicit physical time constants (M2)."""

from __future__ import annotations

import math
from typing import Any, Protocol

import torch
from torch import Tensor

from neurogenesis.config.schema import PlasticityConfig


class LocalPlasticityStrategy(Protocol):
    """Protocol for separate local non-backpropagation plasticity strategies."""

    @property
    def rule_name(self) -> str:
        """Identifier of the plasticity strategy."""

    def reset(self) -> None:
        """Reset ephemeral intra-episode plasticity traces."""

    def apply(
        self,
        weight: Tensor,
        pre_spikes: Tensor,
        post_spikes: Tensor,
        dt_ms: float,
        *,
        modulator: float = 0.0,
    ) -> float:
        """Apply local update in-place to `weight` and return L2 weight delta norm."""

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


def _normalize_spike_pair(
    pre_spikes: Tensor,
    post_spikes: Tensor,
    pre_dim: int,
    post_dim: int,
    dt_ms: float,
) -> tuple[Tensor, Tensor]:
    if dt_ms <= 0.0:
        raise ValueError("dt_ms must be > 0.")
    pre = pre_spikes.detach().to(dtype=torch.float32)
    post = post_spikes.detach().to(dtype=torch.float32)
    if pre.ndim == 3:
        if pre.shape[1] != 1:
            raise ValueError(f"Plasticity expects batch_size=1, got shape {tuple(pre.shape)}.")
        pre = pre.squeeze(1)
    if post.ndim == 3:
        if post.shape[1] != 1:
            raise ValueError(f"Plasticity expects batch_size=1, got shape {tuple(post.shape)}.")
        post = post.squeeze(1)
    if pre.ndim != 2 or post.ndim != 2:
        raise ValueError("Spike trains must have shape (num_steps, dim) or (num_steps, 1, dim).")
    if pre.shape[0] != post.shape[0]:
        raise ValueError("pre_spikes and post_spikes must have identical num_steps.")
    if pre.shape[1] != pre_dim or post.shape[1] != post_dim:
        raise ValueError(
            f"Expected dims ({pre_dim}, {post_dim}), got ({pre.shape[1]}, {post.shape[1]})."
        )
    return pre, post


def _advance_pair_coincidence(
    pre_trace: Tensor,
    post_trace: Tensor,
    pre: Tensor,
    post: Tensor,
    *,
    dt_ms: float,
    config: PlasticityConfig,
) -> Tensor:
    decay_plus = math.exp(-dt_ms / config.tau_plus_ms)
    decay_minus = math.exp(-dt_ms / config.tau_minus_ms)
    coincidence = torch.zeros((post.shape[1], pre.shape[1]), dtype=torch.float32)
    for t in range(pre.shape[0]):
        pre_trace.mul_(decay_plus)
        post_trace.mul_(decay_minus)
        pre_t = pre[t]
        post_t = post[t]
        # Accumulate coincident pair updates before current-tick spikes so dt=0 yields 0.
        coincidence.add_(torch.outer(post_t, pre_trace), alpha=config.a_plus)
        coincidence.add_(torch.outer(post_trace, pre_t), alpha=-config.a_minus)
        pre_trace.add_(pre_t)
        post_trace.add_(post_t)
    return coincidence


def _apply_bounded_delta(weight: Tensor, delta_w: Tensor, config: PlasticityConfig) -> float:
    with torch.no_grad():
        before = weight.detach().clone()
        updated = before + delta_w
        if config.row_l2_max is not None:
            norms = torch.linalg.vector_norm(updated, dim=1, keepdim=True)
            scale = torch.clamp(config.row_l2_max / norms.clamp(min=1e-12), max=1.0)
            updated = updated * scale
        updated = torch.clamp(updated, min=config.w_min, max=config.w_max)
        weight.copy_(updated)
        return float(torch.linalg.vector_norm(weight - before).item())


class PairSTDP:
    """Two-factor pair-based additive STDP (`LEARNING_RULES.md` §2).

    Discrete exponential-trace realization of:
        dt = t_post - t_pre
        Delta w = +A_+ * exp(-dt / tau_+)   for dt > 0 (pre before post: potentiation)
        Delta w = -A_- * exp( dt / tau_-)   for dt < 0 (post before pre: depression)
        Delta w = 0                         for dt = 0 (same-tick coincidence)

    Updated weights are clamped to `[w_min, w_max]` after applying optional per-row
    L2 norm clipping (`row_l2_max`). Note that clipping alters dynamics near bounds.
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
        """Zero pre- and post-synaptic spike traces."""
        self.pre_trace.zero_()
        self.post_trace.zero_()

    def compute_delta(self, pre_spikes: Tensor, post_spikes: Tensor, dt_ms: float) -> Tensor:
        """Advance pair traces across spike trains and return weight delta `(post_dim, pre_dim)`."""
        pre, post = _normalize_spike_pair(
            pre_spikes, post_spikes, self.pre_dim, self.post_dim, dt_ms
        )
        return _advance_pair_coincidence(
            self.pre_trace, self.post_trace, pre, post, dt_ms=dt_ms, config=self.config
        )

    def apply(
        self,
        weight: Tensor,
        pre_spikes: Tensor,
        post_spikes: Tensor,
        dt_ms: float,
        *,
        modulator: float = 0.0,
    ) -> float:
        """Apply bounded two-factor pair STDP in-place and return L2 weight delta norm."""
        _ = modulator  # Two-factor STDP ignores scalar reward/modulator signals.
        delta_w = self.compute_delta(pre_spikes, post_spikes, dt_ms)
        return _apply_bounded_delta(weight, delta_w, self.config)

    def state_dict(self) -> dict[str, Any]:
        return {
            "pre_trace": self.pre_trace.detach().clone(),
            "post_trace": self.post_trace.detach().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pre_trace.copy_(state["pre_trace"])
        self.post_trace.copy_(state["post_trace"])


class RewardModulatedSTDP:
    """Three-factor reward-modulated STDP with eligibility traces (`LEARNING_RULES.md` §3).

    Discrete realization of:
        e_ij(t + dT) = exp(-dT / tau_e) * e_ij(t) + g(pre_i, post_j)
        m_clipped = clip(m_t, -modulator_clip, +modulator_clip)
        Delta w_ij = eta * m_clipped * e_ij(t + dT)

    where `g(pre_i, post_j)` uses the pair-based STDP timing window over `dT = num_steps * dt_ms`
    ms. When `m_clipped == 0`, eligibility updates and decays normally while weights remain
    strictly unchanged (`Delta w == 0`). Updated weights are bounded to `[w_min, w_max]`.
    """

    def __init__(self, pre_dim: int, post_dim: int, config: PlasticityConfig) -> None:
        if pre_dim < 1 or post_dim < 1:
            raise ValueError("pre_dim and post_dim must be >= 1.")
        if config.rule != "rstdp":
            raise ValueError(
                f"RewardModulatedSTDP requires config.rule='rstdp', got {config.rule!r}."
            )
        self.pre_dim = pre_dim
        self.post_dim = post_dim
        self.config = config
        self.pre_trace = torch.zeros(pre_dim, dtype=torch.float32)
        self.post_trace = torch.zeros(post_dim, dtype=torch.float32)
        self.eligibility_trace = torch.zeros((post_dim, pre_dim), dtype=torch.float32)

    @property
    def rule_name(self) -> str:
        return "rstdp"

    def reset(self) -> None:
        """Zero pair traces and synaptic eligibility matrix."""
        self.pre_trace.zero_()
        self.post_trace.zero_()
        self.eligibility_trace.zero_()

    def update_eligibility(self, pre_spikes: Tensor, post_spikes: Tensor, dt_ms: float) -> Tensor:
        """Decay synaptic eligibility over `num_steps * dt_ms` and add pair coincidence."""
        pre, post = _normalize_spike_pair(
            pre_spikes, post_spikes, self.pre_dim, self.post_dim, dt_ms
        )
        step_duration_ms = float(pre.shape[0]) * dt_ms
        self.eligibility_trace.mul_(math.exp(-step_duration_ms / self.config.tau_e_ms))
        coincidence = _advance_pair_coincidence(
            self.pre_trace, self.post_trace, pre, post, dt_ms=dt_ms, config=self.config
        )
        self.eligibility_trace.add_(coincidence)
        return self.eligibility_trace

    def apply(
        self,
        weight: Tensor,
        pre_spikes: Tensor,
        post_spikes: Tensor,
        dt_ms: float,
        *,
        modulator: float = 0.0,
    ) -> float:
        """Update eligibility trace and apply three-factor weight update modulated by `m_t`."""
        self.update_eligibility(pre_spikes, post_spikes, dt_ms)
        m_clipped = max(
            -self.config.modulator_clip, min(self.config.modulator_clip, float(modulator))
        )
        if m_clipped == 0.0:
            return 0.0
        delta_w = self.eligibility_trace * (self.config.eligibility_lr * m_clipped)
        return _apply_bounded_delta(weight, delta_w, self.config)

    def state_dict(self) -> dict[str, Any]:
        return {
            "pre_trace": self.pre_trace.detach().clone(),
            "post_trace": self.post_trace.detach().clone(),
            "eligibility_trace": self.eligibility_trace.detach().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pre_trace.copy_(state["pre_trace"])
        self.post_trace.copy_(state["post_trace"])
        self.eligibility_trace.copy_(state["eligibility_trace"])


def build_plasticity_strategy(
    pre_dim: int,
    post_dim: int,
    config: PlasticityConfig,
) -> LocalPlasticityStrategy:
    """Instantiate the configured local plasticity strategy (`stdp` or `rstdp`)."""
    if config.rule == "stdp":
        return PairSTDP(pre_dim=pre_dim, post_dim=post_dim, config=config)
    if config.rule == "rstdp":
        return RewardModulatedSTDP(pre_dim=pre_dim, post_dim=post_dim, config=config)
    raise ValueError(f"No local plasticity strategy for rule={config.rule!r}.")
