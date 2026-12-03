"""Minimal M1 LIF spiking neural network, serialization, and Q-learner baseline."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from neurogenesis.config.schema import (
    ExplorationConfig,
    PlasticityConfig,
    PredictionConfig,
    SNNConfig,
)
from neurogenesis.learners.exploration import ExplorationStrategy, build_exploration_strategy
from neurogenesis.learners.lif import LIFCell, LIFConfig
from neurogenesis.learners.plasticity import (
    LocalPlasticityStrategy,
    build_plasticity_strategy,
    encode_rate_spikes,
)
from neurogenesis.learners.prediction import NextStatePredictor

Observation = tuple[float, ...]


@dataclass(frozen=True)
class SpikingForwardResult:
    """Output and full T-step spiking trace from one SpikingPolicyNetwork pass."""

    readout: Tensor
    spikes: Tensor  # shape (num_steps, batch, hidden_size)
    membranes_mv: Tensor  # shape (num_steps, batch, hidden_size)


class SpikingPolicyNetwork(nn.Module):
    """Feed-forward LIF hidden population with linear spike-rate action readout.

    At each observation, the hidden LIF layer is driven for `num_steps` ticks of
    `dt_ms` by scaled linear input current `fc_in(obs) * input_scale_na` [nA].
    Hidden membrane potential and refractory state carry across steps until
    `reset_state()` is called (typically at episode boundaries).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        config: SNNConfig | None = None,
        *,
        num_heads: int = 1,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if input_dim < 1 or output_dim < 1:
            raise ValueError("input_dim and output_dim must be >= 1.")
        if num_heads < 1:
            raise ValueError("num_heads must be >= 1.")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        self.config = config or SNNConfig()

        self.fc_in = nn.Linear(input_dim, self.config.hidden_size)
        self.lif = LIFCell(
            size=self.config.hidden_size,
            config=LIFConfig(
                tau_m_ms=self.config.tau_m_ms,
                v_rest_mv=self.config.v_rest_mv,
                v_th_mv=self.config.v_th_mv,
                v_reset_mv=self.config.v_reset_mv,
                r_m_mohm=self.config.r_m_mohm,
                dt_ms=self.config.dt_ms,
                refractory_ms=self.config.refractory_ms,
                surrogate_slope=self.config.surrogate_slope,
            ),
        )
        self.fc_out = nn.Linear(self.config.hidden_size, output_dim)
        self.extra_heads = nn.ModuleList(
            [nn.Linear(self.config.hidden_size, output_dim) for _ in range(num_heads - 1)]
        )
        self._init_weights(seed)

    def _init_weights(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            nn.init.normal_(self.fc_in.weight, mean=0.0, std=0.35, generator=gen)
            # Positive initial current bias keeps initial LIF population weakly active.
            nn.init.uniform_(self.fc_in.bias, a=0.25, b=0.75, generator=gen)
            nn.init.normal_(self.fc_out.weight, mean=0.0, std=0.05, generator=gen)
            nn.init.zeros_(self.fc_out.bias)
            for head in self.extra_heads:
                assert isinstance(head, nn.Linear)
                nn.init.normal_(head.weight, mean=0.0, std=0.05, generator=gen)
                nn.init.zeros_(head.bias)

    def _head_for(self, task_index: int) -> nn.Module:
        if not (0 <= task_index < self.num_heads):
            raise ValueError(f"task_index {task_index} is outside [0, {self.num_heads}).")
        return self.fc_out if task_index == 0 else self.extra_heads[task_index - 1]

    def reset_state(self, batch_size: int = 1) -> None:
        """Reset hidden LIF membrane potentials and refractory timers."""
        self.lif.reset_state(batch_size=batch_size)

    def forward(
        self,
        x: Tensor,
        *,
        initial_state: tuple[Tensor, Tensor] | None = None,
        persist_state: bool = True,
        task_index: int = 0,
    ) -> SpikingForwardResult:
        """Run `num_steps` LIF ticks and return readout Q-values plus spike/membrane traces."""
        squeeze = x.ndim == 1
        inp = x.unsqueeze(0) if squeeze else x
        if inp.ndim != 2 or inp.shape[1] != self.input_dim:
            raise ValueError(f"Expected shape (batch, {self.input_dim}) or ({self.input_dim},).")

        batch_size = inp.shape[0]
        if initial_state is not None:
            membrane, refractory = initial_state
        else:
            if self.lif.membrane_mv.shape[0] != batch_size:
                self.lif.reset_state(batch_size=batch_size)
            membrane = self.lif.membrane_mv
            refractory = self.lif.refractory_ms_remaining

        drive_na = self.fc_in(inp) * self.config.input_scale_na
        spike_steps: list[Tensor] = []
        membrane_steps: list[Tensor] = []
        for _ in range(self.config.num_steps):
            spikes, membrane, refractory = self.lif.step_dynamics(drive_na, membrane, refractory)
            spike_steps.append(spikes)
            membrane_steps.append(membrane)

        if persist_state:
            self.lif.membrane_mv = membrane.detach()
            self.lif.refractory_ms_remaining = refractory.detach()

        spike_train = torch.stack(spike_steps, dim=0)
        membrane_trace = torch.stack(membrane_steps, dim=0)
        rates = spike_train.mean(dim=0)
        readout = self._head_for(task_index)(rates)
        if squeeze:
            readout = readout.squeeze(0)
        return SpikingForwardResult(
            readout=readout,
            spikes=spike_train,
            membranes_mv=membrane_trace,
        )

    def save(self, path: str | Path) -> Path:
        """Serialize network weights, LIF buffers, and architecture config to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": 1,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "num_heads": self.num_heads,
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> SpikingPolicyNetwork:
        """Restore network weights, LIF state buffers, and architecture config."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if int(payload["schema_version"]) != 1:
            raise ValueError(f"Unsupported checkpoint schema_version: {payload['schema_version']}")
        cfg = SNNConfig(**payload["config"])
        net = cls(
            input_dim=int(payload["input_dim"]),
            output_dim=int(payload["output_dim"]),
            config=cfg,
            num_heads=int(payload.get("num_heads", 1)),
        )
        state_dict = payload["state_dict"]
        net.lif.reset_state(batch_size=int(state_dict["lif.membrane_mv"].shape[0]))
        net.load_state_dict(state_dict)
        return net


class SNNQLearner:
    """M1 LIF spiking Q-learner with optional surrogate-gradient TD(0) updates.

    Set `trainable=False` for the fixed-weight SNN baseline (`BASELINES.md` #5) or
    `trainable=True` for the surrogate-gradient trainable SNN baseline (`#6`).
    """

    def __init__(
        self,
        observation_dim: int,
        action_count: int,
        *,
        snn_config: SNNConfig | None = None,
        plasticity_config: PlasticityConfig | None = None,
        prediction_config: PredictionConfig | None = None,
        exploration_config: ExplorationConfig | None = None,
        learning_rate: float = 0.01,
        discount: float = 0.95,
        epsilon: float = 0.1,
        trainable: bool = True,
        num_heads: int = 1,
        target_sync_steps: int = 0,
        trunk_lr_scale: float = 1.0,
        post_phase0_trunk_lr_scale: float = 1.0,
        split_trunk_param_groups: bool | None = None,
        seed: int = 0,
    ) -> None:
        if num_heads < 1:
            raise ValueError("num_heads must be >= 1.")
        if num_heads > 1 and plasticity_config is not None and plasticity_config.enabled:
            raise ValueError("task_head mode does not support local plasticity.")
        if (
            isinstance(target_sync_steps, bool)
            or not isinstance(target_sync_steps, int)
            or target_sync_steps < 0
        ):
            raise ValueError("target_sync_steps must be an integer >= 0.")
        self.observation_dim = observation_dim
        self.action_count = action_count
        self.num_heads = num_heads
        self._active_task_index = 0
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.plasticity_config = plasticity_config
        self.exploration_config = exploration_config
        self._exploration: ExplorationStrategy = build_exploration_strategy(exploration_config)
        resolved_prediction = (
            prediction_config
            if prediction_config is not None
            else (
                PredictionConfig()
                if exploration_config is not None
                and exploration_config.strategy in ("prediction_error", "learning_progress")
                else None
            )
        )
        self.prediction_config = resolved_prediction
        self.predictor: NextStatePredictor | None = (
            NextStatePredictor(
                state_dim=observation_dim,
                action_count=action_count,
                obs_dim=observation_dim,
                config=resolved_prediction,
                seed=seed,
            )
            if resolved_prediction is not None
            else None
        )
        self._last_prediction_error: float = 0.0
        self._last_intrinsic_reward: float = 0.0
        self._in_plasticity: LocalPlasticityStrategy | None = None
        self._out_plasticity: LocalPlasticityStrategy | None = None
        self._replay_in_plasticity: LocalPlasticityStrategy | None = None
        self._replay_out_plasticity: LocalPlasticityStrategy | None = None
        self.plasticity_rule: str

        if plasticity_config is not None and plasticity_config.enabled:
            if trainable:
                raise ValueError("Local plasticity conditions must set trainable=False.")
            self.trainable = False
            self.plasticity_rule = plasticity_config.rule
            hidden_dim = (snn_config or SNNConfig()).hidden_size
            self._in_plasticity = build_plasticity_strategy(
                observation_dim, hidden_dim, plasticity_config
            )
            self._out_plasticity = build_plasticity_strategy(
                hidden_dim, action_count, plasticity_config
            )
            self._replay_in_plasticity = build_plasticity_strategy(
                observation_dim, hidden_dim, plasticity_config
            )
            self._replay_out_plasticity = build_plasticity_strategy(
                hidden_dim, action_count, plasticity_config
            )
        else:
            self.trainable = trainable
            self.plasticity_rule = "surrogate" if trainable else "fixed"

        if target_sync_steps > 0 and not self.trainable:
            raise ValueError("target_sync_steps > 0 is only supported for trainable surrogate SNN.")
        for scale_name, scale_val in (
            ("trunk_lr_scale", trunk_lr_scale),
            ("post_phase0_trunk_lr_scale", post_phase0_trunk_lr_scale),
        ):
            if isinstance(scale_val, bool) or not isinstance(scale_val, (int, float)):
                raise ValueError(f"{scale_name} must be a finite float in (0, 1].")
            if not math.isfinite(scale_val) or not (0.0 < scale_val <= 1.0):
                raise ValueError(f"{scale_name} must be in (0, 1].")
            if float(scale_val) != 1.0 and not self.trainable:
                raise ValueError(
                    f"{scale_name} != 1.0 is only supported for trainable surrogate SNN."
                )
        if float(trunk_lr_scale) != 1.0 and float(post_phase0_trunk_lr_scale) != 1.0:
            raise ValueError(
                "trunk_lr_scale != 1.0 and post_phase0_trunk_lr_scale != 1.0 "
                "cannot be set simultaneously."
            )
        self.target_sync_steps = target_sync_steps
        self.trunk_lr_scale = float(trunk_lr_scale)
        self.post_phase0_trunk_lr_scale = float(post_phase0_trunk_lr_scale)
        self._phase0_boundary_crossed = False
        self._active_trunk_lr_scale = self.trunk_lr_scale
        self.split_trunk_param_groups = bool(
            self.trainable
            and (
                (self.trunk_lr_scale != 1.0 or self.post_phase0_trunk_lr_scale != 1.0)
                if split_trunk_param_groups is None
                else split_trunk_param_groups
            )
        )
        self._td_update_count = 0
        self._target_sync_count = 0

        self._rng = random.Random(seed)
        self.network = SpikingPolicyNetwork(
            input_dim=observation_dim,
            output_dim=action_count,
            config=snn_config,
            num_heads=num_heads,
            seed=seed,
        )
        if not self.trainable:
            for param in self.network.parameters():
                param.requires_grad_(False)
        self._target_network: SpikingPolicyNetwork | None = None
        if self.target_sync_steps > 0:
            self._target_network = SpikingPolicyNetwork(
                input_dim=observation_dim,
                output_dim=action_count,
                config=snn_config,
                num_heads=num_heads,
                seed=seed,
            )
            for param in self._target_network.parameters():
                param.requires_grad_(False)
            self._target_network.load_state_dict(self.network.state_dict())
        self._optimizer: torch.optim.Adam | None
        if not self.trainable:
            self._optimizer = None
        elif not self.split_trunk_param_groups:
            self._optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        else:
            self._optimizer = torch.optim.Adam(
                [
                    {
                        "params": list(self.network.fc_in.parameters()),
                        "lr": learning_rate * self.trunk_lr_scale,
                    },
                    {
                        "params": [
                            *self.network.fc_out.parameters(),
                            *self.network.extra_heads.parameters(),
                        ],
                        "lr": learning_rate,
                    },
                ],
                lr=learning_rate,
            )
        self._pre_act_state: tuple[Tensor, Tensor] | None = None
        self._post_act_state: tuple[Tensor, Tensor] | None = None
        self._last_forward: SpikingForwardResult | None = None
        self._last_update_norm: float = 0.0

    def reset_episode(self) -> None:
        self.network.reset_state(batch_size=1)
        if self._in_plasticity is not None:
            self._in_plasticity.reset()
        if self._out_plasticity is not None:
            self._out_plasticity.reset()
        self._exploration.reset_episode()
        self._pre_act_state = None
        self._post_act_state = None
        self._last_forward = None
        self._last_update_norm = 0.0
        self._last_prediction_error = 0.0
        self._last_intrinsic_reward = 0.0

    def set_task_context(self, task_index: int) -> None:
        """Select active task readout head by opaque integer index."""
        if not (0 <= task_index < self.num_heads):
            raise ValueError(f"task_index {task_index} is outside [0, {self.num_heads}).")
        self._active_task_index = task_index

    def set_trunk_lr_scale(self, scale: float) -> None:
        """Update the fc_in Adam parameter-group learning rate scale."""
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            raise ValueError("trunk_lr_scale must be a finite float in (0, 1].")
        if not math.isfinite(scale) or not (0.0 < scale <= 1.0):
            raise ValueError("trunk_lr_scale must be in (0, 1].")
        scale_f = float(scale)
        if not self.trainable or self._optimizer is None:
            if scale_f != 1.0:
                raise ValueError(
                    "trunk_lr_scale != 1.0 is only supported for trainable surrogate SNN."
                )
            self._active_trunk_lr_scale = 1.0
            return
        if not self.split_trunk_param_groups or len(self._optimizer.param_groups) < 2:
            if scale_f != 1.0:
                raise ValueError("Cannot scale fc_in LR on single-group Adam optimizer.")
            self._active_trunk_lr_scale = 1.0
            return
        self._optimizer.param_groups[0]["lr"] = self.learning_rate * scale_f
        self._active_trunk_lr_scale = scale_f

    def cross_phase0_boundary(self) -> bool:
        """Apply post-Phase-0 trunk consolidation once at the Phase 0 -> Phase 1 boundary."""
        if self._phase0_boundary_crossed:
            return False
        self._phase0_boundary_crossed = True
        if self.trainable and self.post_phase0_trunk_lr_scale != 1.0:
            self.set_trunk_lr_scale(self.post_phase0_trunk_lr_scale)
            return True
        return False

    @property
    def phase0_boundary_crossed(self) -> bool:
        """Whether the Phase 0 -> Phase 1 consolidation boundary has been crossed."""
        return self._phase0_boundary_crossed

    @property
    def active_trunk_lr_scale(self) -> float:
        """Currently active fc_in trunk learning-rate multiplier."""
        return self._active_trunk_lr_scale

    def act(self, observation: Observation) -> int:
        obs_t = torch.tensor(observation, dtype=torch.float32)
        self._pre_act_state = (
            self.network.lif.membrane_mv.clone(),
            self.network.lif.refractory_ms_remaining.clone(),
        )
        with torch.no_grad():
            res = self.network(obs_t, persist_state=True, task_index=self._active_task_index)
        self._post_act_state = (
            self.network.lif.membrane_mv.clone(),
            self.network.lif.refractory_ms_remaining.clone(),
        )
        self._last_forward = res
        self._last_update_norm = 0.0
        return self._exploration.select_action(res.readout.tolist(), self.epsilon, self._rng)

    def observe(
        self,
        observation: Observation,
        action: int,
        reward: float,
        next_observation: Observation,
        terminated: bool,
    ) -> float:
        obs_t = torch.tensor(observation, dtype=torch.float32)
        next_obs_t = torch.tensor(next_observation, dtype=torch.float32)
        if self.predictor is not None:
            self._last_prediction_error = self.predictor.update(
                obs_t, action, next_obs_t, split="train"
            )
            self._last_intrinsic_reward = self._exploration.compute_intrinsic_reward(
                self._last_prediction_error
            )
        else:
            self._last_prediction_error = 0.0
            self._last_intrinsic_reward = self._exploration.compute_intrinsic_reward(None)
        effective_reward = float(reward) + self._last_intrinsic_reward
        target_net = self._target_network if self._target_network is not None else self.network
        with torch.no_grad():
            if terminated:
                next_max = 0.0
            else:
                next_res = target_net(
                    next_obs_t,
                    initial_state=self._post_act_state,
                    persist_state=False,
                    task_index=self._active_task_index,
                )
                next_max = float(next_res.readout.max().item())
            target = effective_reward + self.discount * next_max

        return self._td_update_step(
            obs_t,
            action,
            target,
            initial_state=self._pre_act_state,
            cur_res=self._last_forward,
            effective_reward=effective_reward,
            in_plast=self._in_plasticity,
            out_plast=self._out_plasticity,
            record_norm=True,
            task_index=self._active_task_index,
        )

    def _zero_lif_state(self) -> tuple[Tensor, Tensor]:
        cfg = self.network.lif.config
        hidden = self.network.config.hidden_size
        return (
            torch.full((1, hidden), cfg.v_rest_mv, dtype=torch.float32),
            torch.zeros((1, hidden), dtype=torch.float32),
        )

    def observe_replay(
        self,
        observation: Observation,
        action: int,
        reward: float,
        next_observation: Observation,
        terminated: bool,
        *,
        task_index: int | None = None,
    ) -> float:
        """Apply an isolated TD/plasticity update for one replayed transition.

        Uses fresh zero LIF initial state and isolated replay plasticity traces so
        live episode membrane potentials, exploration history, and traces stay intact.
        """
        if not self.trainable and self.plasticity_rule == "fixed":
            return 0.0
        idx = self._active_task_index if task_index is None else task_index
        if not (0 <= idx < self.num_heads):
            raise ValueError(f"task_index {idx} is outside [0, {self.num_heads}).")
        obs_t = torch.tensor(observation, dtype=torch.float32)
        next_obs_t = torch.tensor(next_observation, dtype=torch.float32)
        zero_state = self._zero_lif_state()
        target_net = self._target_network if self._target_network is not None else self.network
        with torch.no_grad():
            if terminated:
                next_max = 0.0
            else:
                next_res = target_net(
                    next_obs_t,
                    initial_state=zero_state,
                    persist_state=False,
                    task_index=idx,
                )
                next_max = float(next_res.readout.max().item())
            target = float(reward) + self.discount * next_max
        if self._replay_in_plasticity is not None:
            self._replay_in_plasticity.reset()
        if self._replay_out_plasticity is not None:
            self._replay_out_plasticity.reset()
        return self._td_update_step(
            obs_t,
            action,
            target,
            initial_state=zero_state,
            cur_res=None,
            effective_reward=float(reward),
            in_plast=self._replay_in_plasticity,
            out_plast=self._replay_out_plasticity,
            record_norm=False,
            task_index=idx,
        )

    def _td_update_step(
        self,
        obs_t: Tensor,
        action: int,
        target: float,
        *,
        initial_state: tuple[Tensor, Tensor] | None,
        cur_res: SpikingForwardResult | None,
        effective_reward: float,
        in_plast: LocalPlasticityStrategy | None,
        out_plast: LocalPlasticityStrategy | None,
        record_norm: bool,
        task_index: int = 0,
    ) -> float:
        if not self.trainable or self._optimizer is None:
            with torch.no_grad():
                resolved_cur = (
                    cur_res
                    if cur_res is not None
                    else self.network(
                        obs_t,
                        initial_state=initial_state,
                        persist_state=False,
                        task_index=task_index,
                    )
                )
                q_cur_val = float(resolved_cur.readout[action].item())
                td_signed = target - q_cur_val
                td_err = abs(td_signed)
                if (
                    in_plast is not None
                    and out_plast is not None
                    and self.plasticity_config is not None
                ):
                    num_steps = self.network.config.num_steps
                    dt_ms = self.network.config.dt_ms
                    pre_in = encode_rate_spikes(
                        obs_t,
                        num_steps,
                        initial_phase=self.plasticity_config.encoding_init_phase,
                    )
                    post_out = torch.zeros((num_steps, 1, self.action_count), dtype=torch.float32)
                    tick_idx = min(
                        num_steps - 1,
                        max(
                            0,
                            int(
                                round((num_steps - 1) * self.plasticity_config.post_spike_fraction)
                            ),
                        ),
                    )
                    post_out[tick_idx, 0, action] = 1.0
                    modulator = (
                        td_signed
                        if self.plasticity_config.modulator_mode == "rpe"
                        else effective_reward
                    )
                    d_in = in_plast.apply(
                        self.network.fc_in.weight,
                        pre_in,
                        resolved_cur.spikes,
                        dt_ms,
                        modulator=modulator,
                    )
                    d_out = out_plast.apply(
                        self.network.fc_out.weight,
                        resolved_cur.spikes,
                        post_out,
                        dt_ms,
                        modulator=modulator,
                    )
                    norm = (d_in * d_in + d_out * d_out) ** 0.5
                else:
                    norm = 0.0
                if record_norm:
                    self._last_update_norm = norm
            return td_err

        self._optimizer.zero_grad()
        pred_res = self.network(
            obs_t,
            initial_state=initial_state,
            persist_state=False,
            task_index=task_index,
        )
        q_cur = pred_res.readout[action]
        target_t = torch.tensor(target, dtype=torch.float32)
        loss = 0.5 * (target_t - q_cur).pow(2)
        loss.backward()

        before = [p.detach().clone() for p in self.network.parameters()] if record_norm else []
        nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
        self._optimizer.step()
        if record_norm:
            sq_diff = sum(
                float((p.detach() - b).pow(2).sum().item())
                for p, b in zip(self.network.parameters(), before, strict=True)
            )
            self._last_update_norm = sq_diff**0.5
        self._td_update_count += 1
        if self.target_sync_steps > 0 and self._td_update_count % self.target_sync_steps == 0:
            self.sync_target()
        return abs(target - float(q_cur.detach().item()))

    def sync_target(self) -> None:
        """Hard-copy live network parameters into the frozen target snapshot."""
        if self._target_network is None:
            return
        with torch.no_grad():
            for target_param, live_param in zip(
                self._target_network.parameters(),
                self.network.parameters(),
                strict=True,
            ):
                target_param.copy_(live_param)
        self._target_sync_count += 1

    @property
    def target_shadow_parameter_count(self) -> int:
        """Non-trainable frozen target snapshot parameter count (0 when disabled)."""
        if self._target_network is None:
            return 0
        return sum(int(p.numel()) for p in self._target_network.parameters())

    @property
    def target_sync_count(self) -> int:
        """Number of completed hard target network parameter copies."""
        return self._target_sync_count

    @property
    def is_plastic(self) -> bool:
        """Whether weights may update during learning."""
        return self.plasticity_rule != "fixed"

    @property
    def exploration_strategy(self) -> str:
        """Active exploration/motivation condition name."""
        return self._exploration.kind

    @property
    def last_intrinsic_reward(self) -> float:
        """Intrinsic bonus computed on the most recent observe() step."""
        return self._last_intrinsic_reward

    @property
    def last_prediction_error(self) -> float:
        """Pre-update prediction MSE from the most recent observe() step."""
        return self._last_prediction_error

    @property
    def last_learning_progress(self) -> float:
        """Latest windowed learning-progress signal LP_t if active."""
        return float(getattr(self._exploration, "last_learning_progress", 0.0))

    def last_step_trace(self) -> tuple[Tensor, Tensor, float] | None:
        """Return `(spikes, membranes_mv, last_update_norm)` from the most recent step."""
        if self._last_forward is None:
            return None
        return (
            self._last_forward.spikes.detach(),
            self._last_forward.membranes_mv.detach(),
            self._last_update_norm,
        )

    def weight_diagnostics(self) -> dict[str, Any]:
        """Return parameter count and per-tensor weight distribution statistics."""
        layers: dict[str, dict[str, float | int]] = {}
        total_sq = 0.0
        total_params = 0
        for name, param in self.network.named_parameters():
            data = param.detach()
            l2 = float(torch.linalg.vector_norm(data).item())
            std = float(data.std(unbiased=False).item()) if data.numel() > 1 else 0.0
            layers[name] = {
                "count": int(data.numel()),
                "l2_norm": round(l2, 6),
                "mean": round(float(data.mean().item()), 6),
                "std": round(std, 6),
                "min": round(float(data.min().item()), 6),
                "max": round(float(data.max().item()), 6),
            }
            total_sq += l2 * l2
            total_params += int(data.numel())
        return {
            "parameter_count": total_params,
            "total_l2_norm": round(total_sq**0.5, 6),
            "layers": layers,
        }

    def save(self, path: str | Path) -> Path:
        """Serialize learner weights, LIF state, optimizer state, and RNG state."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": 1,
            "observation_dim": self.observation_dim,
            "action_count": self.action_count,
            "learning_rate": self.learning_rate,
            "discount": self.discount,
            "epsilon": self.epsilon,
            "trainable": self.trainable,
            "num_heads": self.num_heads,
            "target_sync_steps": self.target_sync_steps,
            "trunk_lr_scale": self.trunk_lr_scale,
            "post_phase0_trunk_lr_scale": self.post_phase0_trunk_lr_scale,
            "split_trunk_param_groups": self.split_trunk_param_groups,
            "phase0_boundary_crossed": self._phase0_boundary_crossed,
            "active_trunk_lr_scale": self._active_trunk_lr_scale,
            "td_update_count": self._td_update_count,
            "target_sync_count": self._target_sync_count,
            "snn_config": asdict(self.network.config),
            "plasticity_config": asdict(self.plasticity_config)
            if self.plasticity_config is not None
            else None,
            "prediction_config": asdict(self.prediction_config)
            if self.prediction_config is not None
            else None,
            "exploration_config": asdict(self.exploration_config)
            if self.exploration_config is not None
            else None,
            "exploration_state": self._exploration.state_dict(),
            "in_plasticity_state": self._in_plasticity.state_dict()
            if self._in_plasticity is not None
            else None,
            "out_plasticity_state": self._out_plasticity.state_dict()
            if self._out_plasticity is not None
            else None,
            "predictor_state_dict": self.predictor.state_dict()
            if self.predictor is not None
            else None,
            "predictor_optimizer_state_dict": self.predictor.optimizer_state_dict()
            if self.predictor is not None
            else None,
            "network_state_dict": self.network.state_dict(),
            "target_network_state_dict": self._target_network.state_dict()
            if self._target_network is not None
            else None,
            "optimizer_state_dict": self._optimizer.state_dict()
            if self._optimizer is not None
            else None,
            "rng_state_json": json.dumps([rng_state[0], list(rng_state[1]), rng_state[2]])
            if (rng_state := self._rng.getstate())
            else "",
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> SNNQLearner:
        """Restore SNNQLearner with identical parameters, LIF state, optimizer, and RNG."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if int(payload["schema_version"]) != 1:
            raise ValueError(f"Unsupported learner checkpoint version: {payload['schema_version']}")
        plasticity_raw = payload.get("plasticity_config")
        prediction_raw = payload.get("prediction_config")
        exploration_raw = payload.get("exploration_config")
        trunk_lr_scale = float(payload.get("trunk_lr_scale", 1.0))
        post_phase0_trunk_lr_scale = float(payload.get("post_phase0_trunk_lr_scale", 1.0))
        split_trunk_param_groups = bool(
            payload.get(
                "split_trunk_param_groups",
                trunk_lr_scale != 1.0 or post_phase0_trunk_lr_scale != 1.0,
            )
        )
        phase0_boundary_crossed = bool(payload.get("phase0_boundary_crossed", False))
        learner = cls(
            observation_dim=int(payload["observation_dim"]),
            action_count=int(payload["action_count"]),
            snn_config=SNNConfig(**payload["snn_config"]),
            plasticity_config=PlasticityConfig(**plasticity_raw)
            if plasticity_raw is not None
            else None,
            prediction_config=PredictionConfig(**prediction_raw)
            if prediction_raw is not None
            else None,
            exploration_config=ExplorationConfig(**exploration_raw)
            if exploration_raw is not None
            else None,
            learning_rate=float(payload["learning_rate"]),
            discount=float(payload["discount"]),
            epsilon=float(payload["epsilon"]),
            trainable=bool(payload["trainable"]),
            num_heads=int(payload.get("num_heads", 1)),
            target_sync_steps=int(payload.get("target_sync_steps", 0)),
            trunk_lr_scale=trunk_lr_scale,
            post_phase0_trunk_lr_scale=post_phase0_trunk_lr_scale,
            split_trunk_param_groups=split_trunk_param_groups,
        )
        learner._phase0_boundary_crossed = phase0_boundary_crossed
        default_active_scale = (
            post_phase0_trunk_lr_scale
            if phase0_boundary_crossed and post_phase0_trunk_lr_scale != 1.0
            else trunk_lr_scale
        )
        learner._active_trunk_lr_scale = float(
            payload.get("active_trunk_lr_scale", default_active_scale)
        )
        if payload.get("exploration_state") is not None:
            learner._exploration.load_state_dict(payload["exploration_state"])
        state_dict = payload["network_state_dict"]
        learner.network.lif.reset_state(batch_size=int(state_dict["lif.membrane_mv"].shape[0]))
        learner.network.load_state_dict(state_dict)
        learner._td_update_count = int(payload.get("td_update_count", 0))
        learner._target_sync_count = int(payload.get("target_sync_count", 0))
        target_state = payload.get("target_network_state_dict")
        if learner._target_network is not None:
            if target_state is not None:
                learner._target_network.lif.reset_state(
                    batch_size=int(target_state["lif.membrane_mv"].shape[0])
                )
                learner._target_network.load_state_dict(target_state)
            else:
                learner._target_network.load_state_dict(state_dict)
            for param in learner._target_network.parameters():
                param.requires_grad_(False)
        if learner._in_plasticity is not None and payload.get("in_plasticity_state") is not None:
            learner._in_plasticity.load_state_dict(payload["in_plasticity_state"])
        if learner._out_plasticity is not None and payload.get("out_plasticity_state") is not None:
            learner._out_plasticity.load_state_dict(payload["out_plasticity_state"])
        if learner.predictor is not None and payload.get("predictor_state_dict") is not None:
            learner.predictor.load_state_dict(payload["predictor_state_dict"])
            if payload.get("predictor_optimizer_state_dict") is not None:
                learner.predictor.load_optimizer_state_dict(
                    payload["predictor_optimizer_state_dict"]
                )
        if learner._optimizer is not None and payload["optimizer_state_dict"] is not None:
            learner._optimizer.load_state_dict(payload["optimizer_state_dict"])
        rng_ver, rng_internal, rng_gauss = json.loads(payload["rng_state_json"])
        learner._rng.setstate((rng_ver, tuple(rng_internal), rng_gauss))
        return learner
