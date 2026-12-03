"""Typed experiment configuration schemas with explicit validation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SplitName = Literal["train", "val", "test"]
LearnerKind = Literal[
    "random",
    "tabular_q",
    "linear_rate",
    "snn_fixed",
    "snn_surrogate",
    "snn_stdp",
    "snn_rstdp",
]
PlasticityRule = Literal["fixed", "stdp", "rstdp"]
ModulatorMode = Literal["rpe", "reward"]
ExplorationKind = Literal["random", "reward_only", "prediction_error", "learning_progress"]
EvictionPolicy = Literal["fifo", "reservoir", "per_task_fifo"]
ReplayPolicy = Literal["uniform", "task_balanced"]
TaskContextMode = Literal["none", "onehot_input", "task_head"]
MetaParameterName = Literal["learning_rate", "eligibility_lr", "tau_e_ms", "replay_steps"]

META_PARAMETER_WHITELIST: frozenset[str] = frozenset(
    {"learning_rate", "eligibility_lr", "tau_e_ms", "replay_steps"}
)
META_PARAMETER_HARD_LIMITS: dict[str, tuple[float, float]] = {
    "learning_rate": (1e-5, 1.0),
    "eligibility_lr": (1e-5, 1.0),
    "tau_e_ms": (1.0, 5000.0),
    "replay_steps": (0.0, 10.0),
}


@dataclass(frozen=True)
class TaskContextConfig:
    """Typed Task-IL task-context separation config (EXP-0008)."""

    mode: TaskContextMode = "none"
    num_tasks: int = 3

    def __post_init__(self) -> None:
        if self.mode not in ("none", "onehot_input", "task_head"):
            raise ValueError(f"Unsupported task context mode: {self.mode!r}")
        if (
            isinstance(self.num_tasks, bool)
            or not isinstance(self.num_tasks, int)
            or self.num_tasks < 1
        ):
            raise ValueError("num_tasks must be an integer >= 1.")


@dataclass(frozen=True)
class MetaBound:
    """Hard bounds and step size for one whitelisted meta-plasticity parameter."""

    parameter: MetaParameterName
    min_value: float
    max_value: float
    step_size: float

    def __post_init__(self) -> None:
        if self.parameter not in META_PARAMETER_WHITELIST:
            raise ValueError(
                f"Parameter {self.parameter!r} is not in META_PARAMETER_WHITELIST: "
                f"{sorted(META_PARAMETER_WHITELIST)}"
            )
        for label, val in (
            ("min_value", self.min_value),
            ("max_value", self.max_value),
            ("step_size", self.step_size),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"{label} for {self.parameter!r} must be finite, got {val!r}.")
        if self.step_size <= 0.0:
            raise ValueError(f"step_size for {self.parameter!r} must be > 0.")
        if self.min_value > self.max_value:
            raise ValueError(
                f"min_value ({self.min_value}) must be <= max_value ({self.max_value})."
            )
        hard_min, hard_max = META_PARAMETER_HARD_LIMITS[self.parameter]
        if self.min_value < hard_min or self.max_value > hard_max:
            raise ValueError(
                f"Bounds [{self.min_value}, {self.max_value}] for {self.parameter!r} "
                f"exceed hard limits [{hard_min}, {hard_max}]."
            )
        if self.parameter == "replay_steps" and not (
            float(self.min_value).is_integer()
            and float(self.max_value).is_integer()
            and float(self.step_size).is_integer()
        ):
            raise ValueError("replay_steps bounds and step_size must be integer-valued.")


@dataclass(frozen=True)
class MetaControllerConfig:
    """Typed configuration for slower-timescale bounded meta-plasticity controller."""

    enabled: bool = False
    update_interval_episodes: int = 5
    regression_tolerance: float = 0.02
    bounds: tuple[MetaBound, ...] = ()

    def __post_init__(self) -> None:
        if self.update_interval_episodes < 2:
            raise ValueError("update_interval_episodes must be >= 2 (slower than learner steps).")
        if not math.isfinite(float(self.regression_tolerance)) or self.regression_tolerance < 0.0:
            raise ValueError("regression_tolerance must be finite and >= 0.")
        seen: set[str] = set()
        for bound in self.bounds:
            if bound.parameter in seen:
                raise ValueError(f"Duplicate meta bound for parameter {bound.parameter!r}.")
            seen.add(bound.parameter)
        if self.enabled and not self.bounds:
            raise ValueError("Enabled MetaControllerConfig requires at least one MetaBound.")


@dataclass(frozen=True)
class MemoryConfig:
    """Typed configuration for bounded episodic memory, eviction, and replay schedule."""

    capacity: int = 512  # maximum stored transition records
    eviction_policy: EvictionPolicy = "fifo"
    replay_policy: ReplayPolicy = "uniform"
    replay_steps: int = 0  # replay transitions sampled per online training step (0 disables replay)
    replay_interval: int = 1  # online training step interval between replay triggers

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ValueError("memory capacity must be >= 1.")
        if self.eviction_policy not in ("fifo", "reservoir", "per_task_fifo"):
            raise ValueError(f"Unsupported eviction_policy: {self.eviction_policy!r}")
        if self.replay_policy not in ("uniform", "task_balanced"):
            raise ValueError(f"Unsupported replay_policy: {self.replay_policy!r}")
        if self.replay_steps < 0:
            raise ValueError("replay_steps must be >= 0.")
        if (
            isinstance(self.replay_interval, bool)
            or not isinstance(self.replay_interval, int)
            or self.replay_interval < 1
        ):
            raise ValueError("replay_interval must be an integer >= 1.")


@dataclass(frozen=True)
class ExplorationConfig:
    """Typed exploration and intrinsic-reward configuration."""

    strategy: ExplorationKind = "reward_only"
    intrinsic_scale: float = 0.2  # beta weighting on prediction / LP signal
    intrinsic_max: float = 0.1  # hard cap r_max on per-step intrinsic reward
    lp_window_size: int = 10  # steps W in each non-overlapping learning-progress window
    lp_ema_alpha: float = 0.2  # dimensionless EMA decay factor alpha in (0, 1]

    def __post_init__(self) -> None:
        if self.strategy not in (
            "random",
            "reward_only",
            "prediction_error",
            "learning_progress",
        ):
            raise ValueError(f"Unsupported exploration strategy: {self.strategy!r}")
        if self.intrinsic_scale < 0.0:
            raise ValueError("intrinsic_scale must be >= 0.")
        if self.intrinsic_max < 0.0:
            raise ValueError("intrinsic_max must be >= 0.")
        if self.lp_window_size < 2:
            raise ValueError("lp_window_size must be >= 2.")
        if not (0.0 < self.lp_ema_alpha <= 1.0):
            raise ValueError("lp_ema_alpha must be in (0, 1].")


@dataclass(frozen=True)
class PredictionConfig:
    """Typed configuration for next-state predictor head and held-out evaluation."""

    hidden_dim: int = 32  # hidden MLP units in f_theta(z_t, a_t)
    learning_rate: float = 0.005  # Adam step size for MSE prediction objective
    eval_episodes: int = 10  # held-out val/test rollout episodes per evaluation

    def __post_init__(self) -> None:
        if self.hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.eval_episodes < 1:
            raise ValueError("eval_episodes must be >= 1.")


@dataclass(frozen=True)
class PlasticityConfig:
    """Typed control and local plasticity configuration with explicit units."""

    rule: PlasticityRule = "fixed"
    enabled: bool = False
    a_plus: float = 0.01  # dimensionless potentiation amplitude
    a_minus: float = 0.0105  # dimensionless depression amplitude
    tau_plus_ms: float = 20.0  # ms pre-synaptic potentiation trace time constant
    tau_minus_ms: float = 20.0  # ms post-synaptic depression trace time constant
    tau_e_ms: float = 100.0  # ms eligibility trace decay time constant (R-STDP)
    eligibility_lr: float = 0.05  # dimensionless three-factor step scale eta (R-STDP)
    modulator_clip: float = 1.0  # dimensionless symmetric bound on modulatory signal m_t
    modulator_mode: ModulatorMode = "rpe"  # computational teaching signal: rpe or raw reward
    w_min: float = -2.0  # dimensionless lower synaptic weight bound
    w_max: float = 2.0  # dimensionless upper synaptic weight bound
    row_l2_max: float | None = None  # optional per-row L2 weight norm cap
    encoding_init_phase: float = 0.5  # [0, 1) initial phase for sigma-delta input encoding
    post_spike_fraction: float = 0.5  # [0, 1] normalized tick index for action post-spike

    def __post_init__(self) -> None:
        if self.rule not in ("fixed", "stdp", "rstdp"):
            raise ValueError(f"Unsupported plasticity rule: {self.rule!r}")
        if self.rule == "fixed" and self.enabled:
            raise ValueError("Fixed-weight control requires enabled=False.")
        if self.rule != "fixed" and not self.enabled:
            raise ValueError(f"Plasticity rule {self.rule!r} requires enabled=True.")
        if self.a_plus < 0.0 or self.a_minus < 0.0:
            raise ValueError("a_plus and a_minus must be >= 0.")
        if self.tau_plus_ms <= 0.0 or self.tau_minus_ms <= 0.0 or self.tau_e_ms <= 0.0:
            raise ValueError("tau_plus_ms, tau_minus_ms, and tau_e_ms must be > 0.")
        if self.eligibility_lr <= 0.0:
            raise ValueError("eligibility_lr must be > 0.")
        if self.modulator_clip <= 0.0:
            raise ValueError("modulator_clip must be > 0.")
        if self.modulator_mode not in ("rpe", "reward"):
            raise ValueError(f"Unsupported modulator_mode: {self.modulator_mode!r}")
        if self.w_min >= self.w_max:
            raise ValueError("w_min must be strictly less than w_max.")
        if self.row_l2_max is not None and self.row_l2_max <= 0.0:
            raise ValueError("row_l2_max must be > 0 when set.")
        if not (0.0 <= self.encoding_init_phase < 1.0):
            raise ValueError("encoding_init_phase must be in [0, 1).")
        if not (0.0 <= self.post_spike_fraction <= 1.0):
            raise ValueError("post_spike_fraction must be in [0, 1].")


@dataclass(frozen=True)
class SNNConfig:
    """Configuration for M1 LIF spiking network dynamics and topology."""

    hidden_size: int = 32
    num_steps: int = 8
    tau_m_ms: float = 20.0
    v_rest_mv: float = -70.0
    v_th_mv: float = -55.0
    v_reset_mv: float = -75.0
    r_m_mohm: float = 10.0
    dt_ms: float = 1.0
    refractory_ms: float = 2.0
    input_scale_na: float = 4.0
    surrogate_slope: float = 10.0

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be >= 1.")
        if self.num_steps < 1:
            raise ValueError("num_steps must be >= 1.")
        if self.tau_m_ms <= 0.0:
            raise ValueError("tau_m_ms must be > 0.")
        if self.r_m_mohm <= 0.0:
            raise ValueError("r_m_mohm must be > 0.")
        if self.dt_ms <= 0.0 or self.dt_ms > self.tau_m_ms:
            raise ValueError("dt_ms must satisfy 0 < dt_ms <= tau_m_ms.")
        if self.refractory_ms < 0.0:
            raise ValueError("refractory_ms must be >= 0.")
        if self.v_th_mv <= self.v_rest_mv or self.v_th_mv <= self.v_reset_mv:
            raise ValueError("v_th_mv must be greater than v_rest_mv and v_reset_mv.")
        if self.input_scale_na <= 0.0:
            raise ValueError("input_scale_na must be > 0.")
        if self.surrogate_slope <= 0.0:
            raise ValueError("surrogate_slope must be > 0.")


@dataclass(frozen=True)
class EnvironmentConfig:
    """Configuration for a deterministic synthetic grid-world environment."""

    name: str = "gridworld"
    width: int = 5
    height: int = 5
    max_steps: int = 50
    start: tuple[int, int] = (0, 0)
    goal: tuple[int, int] = (4, 4)
    obstacles: tuple[tuple[int, int], ...] = ((1, 1), (2, 2), (3, 1))
    step_penalty: float = -0.02
    goal_reward: float = 1.0
    noise_dim: int = 0  # unlearnable U(0, 1) noise channels appended to observation
    distractor_cell: tuple[int, int] | None = None  # optional stochastic-TV coordinate

    def __post_init__(self) -> None:
        if self.name != "gridworld":
            raise ValueError(f"Unsupported M0 environment: {self.name!r}")
        if self.width < 2 or self.height < 2:
            raise ValueError("Grid dimensions must be at least 2x2.")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1.")
        if self.noise_dim < 0:
            raise ValueError("noise_dim must be >= 0.")
        for label, coord in (("start", self.start), ("goal", self.goal)):
            x, y = coord
            if not (0 <= x < self.width and 0 <= y < self.height):
                raise ValueError(f"{label} {coord} is outside {self.width}x{self.height} grid.")
        if self.start == self.goal:
            raise ValueError("start and goal must be distinct coordinates.")
        for obs in self.obstacles:
            ox, oy = obs
            if not (0 <= ox < self.width and 0 <= oy < self.height):
                raise ValueError(f"Obstacle {obs} is outside grid bounds.")
            if obs == self.start or obs == self.goal:
                raise ValueError(f"Obstacle {obs} cannot overlap start or goal.")
        if self.distractor_cell is not None:
            dx, dy = self.distractor_cell
            if not (0 <= dx < self.width and 0 <= dy < self.height):
                raise ValueError(f"distractor_cell {self.distractor_cell} is outside grid bounds.")
            if self.distractor_cell in self.obstacles:
                raise ValueError("distractor_cell cannot overlap an obstacle.")
            if self.distractor_cell in (self.start, self.goal):
                raise ValueError("distractor_cell cannot overlap start or goal.")


@dataclass(frozen=True)
class LearnerConfig:
    """Configuration for M0/M1 baseline learners."""

    kind: LearnerKind = "tabular_q"
    learning_rate: float = 0.25
    discount: float = 0.95
    epsilon: float = 0.1
    snn: SNNConfig | None = None
    plasticity: PlasticityConfig | None = None
    prediction: PredictionConfig | None = None
    exploration: ExplorationConfig | None = None
    memory: MemoryConfig | None = None
    meta: MetaControllerConfig | None = None
    context: TaskContextConfig | None = None
    target_sync_steps: int = 0
    trunk_lr_scale: float = 1.0
    post_phase0_trunk_lr_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in (
            "random",
            "tabular_q",
            "linear_rate",
            "snn_fixed",
            "snn_surrogate",
            "snn_stdp",
            "snn_rstdp",
        ):
            raise ValueError(f"Unsupported learner kind: {self.kind!r}")
        if not (0.0 < self.learning_rate <= 1.0):
            raise ValueError("learning_rate must be in (0, 1].")
        if not (0.0 <= self.discount <= 1.0):
            raise ValueError("discount must be in [0, 1].")
        if not (0.0 <= self.epsilon <= 1.0):
            raise ValueError("epsilon must be in [0, 1].")
        if isinstance(self.target_sync_steps, bool) or not isinstance(self.target_sync_steps, int):
            raise ValueError("target_sync_steps must be an integer >= 0.")
        if self.target_sync_steps < 0:
            raise ValueError("target_sync_steps must be >= 0.")
        if self.target_sync_steps > 0 and self.kind not in ("linear_rate", "snn_surrogate"):
            raise ValueError(
                "target_sync_steps > 0 is only supported for TD learners "
                "('linear_rate', 'snn_surrogate')."
            )
        for scale_name, scale_val in (
            ("trunk_lr_scale", self.trunk_lr_scale),
            ("post_phase0_trunk_lr_scale", self.post_phase0_trunk_lr_scale),
        ):
            if isinstance(scale_val, bool) or not isinstance(scale_val, (int, float)):
                raise ValueError(f"{scale_name} must be a finite float in (0, 1].")
            if not math.isfinite(scale_val) or not (0.0 < scale_val <= 1.0):
                raise ValueError(f"{scale_name} must be in (0, 1].")
            if scale_val != 1.0 and self.kind != "snn_surrogate":
                raise ValueError(f"{scale_name} != 1.0 is only supported for 'snn_surrogate'.")
        if self.trunk_lr_scale != 1.0 and self.post_phase0_trunk_lr_scale != 1.0:
            raise ValueError(
                "trunk_lr_scale != 1.0 and post_phase0_trunk_lr_scale != 1.0 "
                "cannot be set simultaneously."
            )
        if (
            self.kind == "snn_fixed"
            and self.plasticity is not None
            and (self.plasticity.rule != "fixed" or self.plasticity.enabled)
        ):
            raise ValueError(
                "snn_fixed control condition requires fixed rule with plasticity disabled."
            )
        if (
            self.kind == "snn_stdp"
            and self.plasticity is not None
            and (self.plasticity.rule != "stdp" or not self.plasticity.enabled)
        ):
            raise ValueError("snn_stdp requires plasticity rule='stdp' with enabled=True.")
        if (
            self.kind == "snn_rstdp"
            and self.plasticity is not None
            and (self.plasticity.rule != "rstdp" or not self.plasticity.enabled)
        ):
            raise ValueError("snn_rstdp requires plasticity rule='rstdp' with enabled=True.")
        if self.kind == "snn_surrogate" and self.plasticity is not None and self.plasticity.enabled:
            raise ValueError("snn_surrogate cannot enable local plasticity; use snn_stdp/rstdp.")
        if self.context is not None and self.context.mode != "none":
            if self.kind == "random":
                raise ValueError(
                    "random policy ignores observations and only supports context mode 'none'."
                )
            if self.kind == "tabular_q" and self.context.mode == "task_head":
                raise ValueError("tabular_q supports context mode 'none' or 'onehot_input' only.")
            if (
                self.plasticity is not None
                and self.plasticity.enabled
                and self.context.mode == "task_head"
            ):
                raise ValueError("local plasticity learners do not support task_head mode.")


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level typed experiment configuration."""

    schema_version: int = 1
    experiment_id: str = "EXP-0000-smoke"
    seed: int = 42
    split: SplitName = "train"
    episodes: int = 20
    output_dir: str = "artifacts"
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    learner: LearnerConfig = field(default_factory=LearnerConfig)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"Unsupported config schema_version: {self.schema_version}")
        if not self.experiment_id.strip():
            raise ValueError("experiment_id must be non-empty.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {self.split!r}")
        if self.episodes < 1:
            raise ValueError("episodes must be >= 1.")
        if not self.output_dir.strip():
            raise ValueError("output_dir must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON/YAML-compatible dictionary."""
        data = asdict(self)
        data["environment"]["start"] = list(self.environment.start)
        data["environment"]["goal"] = list(self.environment.goal)
        data["environment"]["obstacles"] = [list(obs) for obs in self.environment.obstacles]
        if self.environment.distractor_cell is not None:
            data["environment"]["distractor_cell"] = list(self.environment.distractor_cell)
        if self.learner.context is None or self.learner.context.mode == "none":
            data["learner"].pop("context", None)
        if self.learner.target_sync_steps == 0:
            data["learner"].pop("target_sync_steps", None)
        if self.learner.trunk_lr_scale == 1.0:
            data["learner"].pop("trunk_lr_scale", None)
        if self.learner.post_phase0_trunk_lr_scale == 1.0:
            data["learner"].pop("post_phase0_trunk_lr_scale", None)
        if self.learner.memory is not None and self.learner.memory.replay_interval == 1:
            data["learner"]["memory"].pop("replay_interval", None)
        return data

    def config_hash(self) -> str:
        """Compute deterministic SHA-256 hash of canonicalized configuration."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
