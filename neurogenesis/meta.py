"""Bounded slow-timescale meta-plasticity controller with frozen incumbent (T050)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

from neurogenesis.config.schema import (
    META_PARAMETER_WHITELIST,
    LearnerConfig,
    MetaBound,
    MetaControllerConfig,
    MetaParameterName,
    SplitName,
)
from neurogenesis.learners.baselines import LinearRateLearner, Policy, TabularQLearner
from neurogenesis.learners.snn import SNNQLearner


@dataclass(frozen=True)
class MetaChangeRecord:
    """Immutable audit log entry for a single bounded meta-parameter update."""

    change_index: int
    episode: int
    step_index: int
    parameter: MetaParameterName
    before_value: float | int
    after_value: float | int
    action: Literal["step", "rollback"]
    signal_score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-compatible dictionary."""
        return asdict(self)


def _initial_meta_params(incumbent: LearnerConfig) -> dict[MetaParameterName, float | int]:
    """Extract initial whitelisted parameter values from frozen incumbent config."""
    return {
        "learning_rate": float(incumbent.learning_rate),
        "eligibility_lr": (
            float(incumbent.plasticity.eligibility_lr) if incumbent.plasticity is not None else 0.05
        ),
        "tau_e_ms": (
            float(incumbent.plasticity.tau_e_ms) if incumbent.plasticity is not None else 100.0
        ),
        "replay_steps": int(incumbent.memory.replay_steps) if incumbent.memory is not None else 0,
    }


def apply_meta_params_to_learner(
    learner: Policy,
    params: dict[MetaParameterName, float | int],
) -> None:
    """Apply bounded whitelisted meta-parameters to an active learner instance."""
    lr = float(params["learning_rate"])
    if isinstance(learner, (TabularQLearner, LinearRateLearner)):
        learner.learning_rate = lr
        return
    if isinstance(learner, SNNQLearner):
        learner.learning_rate = lr
        if learner._optimizer is not None:
            for group in learner._optimizer.param_groups:
                group["lr"] = lr
        if learner.plasticity_config is not None and learner.plasticity_config.rule == "rstdp":
            updated_plast = replace(
                learner.plasticity_config,
                eligibility_lr=float(params["eligibility_lr"]),
                tau_e_ms=float(params["tau_e_ms"]),
            )
            learner.plasticity_config = updated_plast
            for strat in (
                learner._in_plasticity,
                learner._out_plasticity,
                learner._replay_in_plasticity,
                learner._replay_out_plasticity,
            ):
                if strat is not None:
                    strat.config = updated_plast  # type: ignore[attr-defined]


class MetaController:
    """Slow-timescale bounded controller over whitelisted learner hyperparameters.

    The controller keeps `incumbent_config` frozen as the immutable reference, rejects
    any out-of-whitelist or out-of-bounds parameter mutation, rejects `split='test'`
    signals, updates strictly on episode intervals (`update_interval_episodes >= 2`),
    and logs every parameter change with before/after values.
    """

    def __init__(
        self,
        incumbent_config: LearnerConfig,
        *,
        split: SplitName = "train",
    ) -> None:
        if split == "test":
            raise ValueError("MetaController cannot operate on split='test'.")
        self._incumbent_config = incumbent_config
        self._config = incumbent_config.meta or MetaControllerConfig(enabled=False)
        self._bounds: dict[MetaParameterName, MetaBound] = {
            b.parameter: b for b in self._config.bounds
        }
        self._current_params: dict[MetaParameterName, float | int] = _initial_meta_params(
            incumbent_config
        )
        for bound in self._config.bounds:
            init_val = self._current_params[bound.parameter]
            if not (bound.min_value <= float(init_val) <= bound.max_value):
                raise ValueError(
                    f"Incumbent {bound.parameter}={init_val} lies outside configured bounds "
                    f"[{bound.min_value}, {bound.max_value}]."
                )

        self._change_log: list[MetaChangeRecord] = []
        self._window_scores: list[float] = []
        self._best_score: float | None = None
        self._pending_change: MetaChangeRecord | None = None
        self._param_order: tuple[MetaParameterName, ...] = tuple(
            b.parameter for b in self._config.bounds
        )
        self._param_cursor: int = 0
        self._directions: dict[MetaParameterName, int] = dict.fromkeys(self._param_order, 1)

    @property
    def incumbent_config(self) -> LearnerConfig:
        """Frozen incumbent configuration retained as control reference."""
        return self._incumbent_config

    @property
    def config(self) -> MetaControllerConfig:
        return self._config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def current_params(self) -> dict[MetaParameterName, float | int]:
        return dict(self._current_params)

    @property
    def replay_steps(self) -> int:
        return int(self._current_params["replay_steps"])

    @property
    def change_log(self) -> tuple[MetaChangeRecord, ...]:
        return tuple(self._change_log)

    def validate_proposal(self, parameter: str, value: float | int) -> float | int:
        """Validate parameter is whitelisted, configured, and strictly within hard bounds."""
        if parameter not in META_PARAMETER_WHITELIST:
            raise ValueError(
                f"Rejected out-of-whitelist parameter {parameter!r}; "
                f"allowed={sorted(META_PARAMETER_WHITELIST)}."
            )
        if parameter not in self._bounds:
            raise ValueError(
                f"Rejected unconfigured meta parameter {parameter!r}; "
                f"configured={sorted(self._bounds)}."
            )
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Rejected non-finite meta value {value!r} for {parameter!r}.")
        bound = self._bounds[parameter]
        if numeric < bound.min_value or numeric > bound.max_value:
            raise ValueError(
                f"Rejected out-of-bounds value {value} for {parameter!r}; "
                f"bounds=[{bound.min_value}, {bound.max_value}]."
            )
        if parameter == "replay_steps":
            if not numeric.is_integer():
                raise ValueError(f"replay_steps must be an integer, got {value!r}.")
            return int(numeric)
        return round(numeric, 8)

    def apply_proposal(
        self,
        parameter: str,
        value: float | int,
        *,
        episode: int,
        step_index: int,
        signal_score: float,
        reason: str,
        action: Literal["step", "rollback"] = "step",
        learner: Policy | None = None,
    ) -> MetaChangeRecord:
        """Validate and apply a whitelisted bounded change, logging before/after values."""
        validated = self.validate_proposal(parameter, value)
        param_key: MetaParameterName = parameter  # type: ignore[assignment]
        before = self._current_params[param_key]
        self._current_params[param_key] = validated
        if learner is not None:
            apply_meta_params_to_learner(learner, self._current_params)
        record = MetaChangeRecord(
            change_index=len(self._change_log),
            episode=episode,
            step_index=step_index,
            parameter=param_key,
            before_value=before,
            after_value=validated,
            action=action,
            signal_score=round(float(signal_score), 6),
            reason=reason,
        )
        self._change_log.append(record)
        return record

    def _next_candidate(self, param: MetaParameterName) -> float | int | None:
        bound = self._bounds[param]
        before = self._current_params[param]
        direction = self._directions[param]
        for attempt_dir in (direction, -direction):
            raw = float(before) + attempt_dir * bound.step_size
            if bound.min_value <= raw <= bound.max_value:
                self._directions[param] = attempt_dir
                return int(round(raw)) if param == "replay_steps" else round(raw, 8)
            clamped = max(bound.min_value, min(bound.max_value, raw))
            if abs(clamped - float(before)) > 1e-9:
                self._directions[param] = attempt_dir
                return int(round(clamped)) if param == "replay_steps" else round(clamped, 8)
        return None

    def record_episode(
        self,
        *,
        episode: int,
        step_index: int,
        score: float,
        eval_split: SplitName = "train",
        learner: Policy | None = None,
    ) -> MetaChangeRecord | None:
        """Observe one finished training/validation episode and update on the slow timescale."""
        if eval_split == "test":
            raise ValueError("MetaController cannot observe split='test' signals.")
        if not self._config.enabled:
            return None

        self._window_scores.append(float(score))
        if len(self._window_scores) < self._config.update_interval_episodes:
            return None

        window_mean = sum(self._window_scores) / len(self._window_scores)
        self._window_scores.clear()

        if self._best_score is None:
            self._best_score = window_mean
        elif (
            self._pending_change is not None
            and window_mean < self._best_score - self._config.regression_tolerance
        ):
            pending = self._pending_change
            self._pending_change = None
            self._directions[pending.parameter] *= -1
            self._param_cursor = (self._param_cursor + 1) % len(self._param_order)
            return self.apply_proposal(
                pending.parameter,
                pending.before_value,
                episode=episode,
                step_index=step_index,
                signal_score=window_mean,
                reason="regression_rollback",
                action="rollback",
                learner=learner,
            )
        else:
            self._best_score = max(self._best_score, window_mean)
            if self._pending_change is not None:
                self._param_cursor = (self._param_cursor + 1) % len(self._param_order)
                self._pending_change = None

        for offset in range(len(self._param_order)):
            idx = (self._param_cursor + offset) % len(self._param_order)
            param = self._param_order[idx]
            candidate = self._next_candidate(param)
            if candidate is not None and candidate != self._current_params[param]:
                self._param_cursor = idx
                rec = self.apply_proposal(
                    param,
                    candidate,
                    episode=episode,
                    step_index=step_index,
                    signal_score=window_mean,
                    reason="slow_coordinate_step",
                    action="step",
                    learner=learner,
                )
                self._pending_change = rec
                return rec
        return None

    def summary(self) -> dict[str, Any]:
        """Return compact meta-controller summary comparing final params vs incumbent."""
        incumbent_params = _initial_meta_params(self._incumbent_config)
        return {
            "enabled": self._config.enabled,
            "update_interval_episodes": self._config.update_interval_episodes,
            "incumbent_params": incumbent_params,
            "final_params": dict(self._current_params),
            "total_changes": len(self._change_log),
            "rollbacks": sum(1 for c in self._change_log if c.action == "rollback"),
            "change_log": [c.to_dict() for c in self._change_log],
        }
