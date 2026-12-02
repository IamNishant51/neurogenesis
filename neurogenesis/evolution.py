"""M7 controlled candidate mutation schema, bounds validation, and versioned manifests (T070)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch
import yaml

from neurogenesis.config.schema import (
    META_PARAMETER_HARD_LIMITS,
    ExplorationConfig,
    LearnerConfig,
    LearnerKind,
    MemoryConfig,
    MetaBound,
    MetaControllerConfig,
    PlasticityConfig,
    PlasticityRule,
    PredictionConfig,
    SNNConfig,
)
from neurogenesis.curriculum import (
    generate_heldout_eval_tasks,
    task_signature,
)
from neurogenesis.experiments.continual import (
    TaskSpec,
    _evaluate_task,
    compute_continual_metrics,
    default_continual_tasks,
)
from neurogenesis.experiments.manifest import file_sha256
from neurogenesis.experiments.seeds import derive_seed
from neurogenesis.learners.baselines import (
    LinearRateLearner,
    Policy,
    RandomPolicy,
    TabularQLearner,
)
from neurogenesis.learners.snn import SNNQLearner

CANDIDATE_SCHEMA_VERSION = 1
EVALUATION_VERSION = "m7-eval-v1"

APPROVED_LEARNER_VARIANTS: tuple[LearnerKind, ...] = (
    "tabular_q",
    "linear_rate",
    "snn_fixed",
    "snn_surrogate",
    "snn_stdp",
    "snn_rstdp",
)

FORBIDDEN_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "auto_promote",
        "code",
        "code_patch",
        "credentials",
        "dependencies",
        "environment",
        "eval",
        "eval_episodes",
        "evaluation_version",
        "evaluator",
        "exec",
        "heldout_tasks",
        "import",
        "network",
        "network_access",
        "output_dir",
        "packages",
        "patch",
        "promotion",
        "promotion_state",
        "scoring_code",
        "script",
        "seed",
        "seeds",
        "source",
        "source_code",
        "split",
        "test_tasks",
        "topology",
    }
)

FORBIDDEN_KEY_FRAGMENTS: tuple[str, ...] = (
    "auto_promote",
    "code",
    "credential",
    "dependenc",
    "env_",
    "eval",
    "exec",
    "heldout",
    "import",
    "layer",
    "metric",
    "network",
    "package",
    "patch",
    "pip",
    "promot",
    "scor",
    "script",
    "seed",
    "source",
    "split",
    "test",
    "token",
    "topolog",
    "uv_",
)


@dataclass(frozen=True)
class NumericBound:
    """Inclusive hard numeric range constraint for a mutable candidate parameter."""

    min_value: float
    max_value: float
    is_int: bool = False


ALLOWED_NUMERIC_BOUNDS: dict[str, NumericBound] = {
    "learner.learning_rate": NumericBound(*META_PARAMETER_HARD_LIMITS["learning_rate"]),
    "learner.discount": NumericBound(0.5, 0.999),
    "learner.epsilon": NumericBound(0.0, 0.5),
    "learner.snn.hidden_size": NumericBound(4.0, 64.0, is_int=True),
    "learner.snn.num_steps": NumericBound(1.0, 16.0, is_int=True),
    "learner.snn.tau_m_ms": NumericBound(5.0, 100.0),
    "learner.snn.surrogate_slope": NumericBound(1.0, 25.0),
    "learner.plasticity.eligibility_lr": NumericBound(
        *META_PARAMETER_HARD_LIMITS["eligibility_lr"]
    ),
    "learner.plasticity.tau_e_ms": NumericBound(*META_PARAMETER_HARD_LIMITS["tau_e_ms"]),
    "learner.memory.replay_steps": NumericBound(
        *META_PARAMETER_HARD_LIMITS["replay_steps"], is_int=True
    ),
    "learner.memory.capacity": NumericBound(32.0, 2048.0, is_int=True),
    "learner.meta.update_interval_episodes": NumericBound(2.0, 20.0, is_int=True),
    "learner.meta.regression_tolerance": NumericBound(0.0, 0.2),
}

ALLOWED_CHOICE_VALUES: dict[str, tuple[str | bool, ...]] = {
    "learner.kind": APPROVED_LEARNER_VARIANTS,
    "learner.plasticity.enabled": (False, True),
    "learner.exploration.strategy": ("reward_only", "prediction_error", "learning_progress"),
    "learner.memory.eviction_policy": ("fifo", "reservoir"),
    "learner.memory.replay_policy": ("uniform", "task_balanced"),
    "learner.meta.enabled": (False, True),
    "modules.memory_enabled": (False, True),
    "modules.prediction_enabled": (False, True),
}

ALLOWED_MUTATION_FIELDS: frozenset[str] = frozenset(ALLOWED_NUMERIC_BOUNDS) | frozenset(
    ALLOWED_CHOICE_VALUES
)


class CandidateSchemaError(ValueError):
    """Raised when a candidate mutation, limit, or manifest violates M7 safety schema."""


@dataclass(frozen=True)
class CandidateResourceLimits:
    """Hard execution limits enforced on isolated candidate runs."""

    max_wall_clock_sec: float = 30.0
    max_memory_mb: int = 1024
    max_total_env_steps: int = 50_000
    max_artifact_bytes: int = 10_000_000
    network_allowed: bool = False
    credentials_allowed: bool = False

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.max_wall_clock_sec)
            or self.max_wall_clock_sec <= 0.0
            or self.max_wall_clock_sec > 120.0
        ):
            raise CandidateSchemaError("max_wall_clock_sec must be in (0, 120].")
        if isinstance(self.max_memory_mb, bool) or not (64 <= self.max_memory_mb <= 2048):
            raise CandidateSchemaError("max_memory_mb must be an integer in [64, 2048].")
        if isinstance(self.max_total_env_steps, bool) or not (
            1 <= self.max_total_env_steps <= 200_000
        ):
            raise CandidateSchemaError("max_total_env_steps must be an integer in [1, 200000].")
        if isinstance(self.max_artifact_bytes, bool) or not (
            1024 <= self.max_artifact_bytes <= 50_000_000
        ):
            raise CandidateSchemaError("max_artifact_bytes must be an integer in [1024, 50000000].")
        if self.network_allowed is not False:
            raise CandidateSchemaError("Candidate runs cannot enable network_allowed=True.")
        if self.credentials_allowed is not False:
            raise CandidateSchemaError("Candidate runs cannot enable credentials_allowed=True.")


@dataclass(frozen=True)
class CandidateMutationSpec:
    """Validated candidate proposal targeting only whitelisted config mutations."""

    candidate_id: str
    mutations: dict[str, Any]
    rationale: str = ""
    schema_version: int = CANDIDATE_SCHEMA_VERSION
    resource_limits: CandidateResourceLimits = CandidateResourceLimits()

    def __post_init__(self) -> None:
        if self.schema_version != CANDIDATE_SCHEMA_VERSION:
            raise CandidateSchemaError(
                f"Unsupported candidate schema_version: {self.schema_version}"
            )
        if not self.candidate_id.strip():
            raise CandidateSchemaError("candidate_id must be non-empty.")
        if not isinstance(self.mutations, dict) or not self.mutations:
            raise CandidateSchemaError("mutations must be a non-empty mapping.")
        validate_mutation_dict(self.mutations)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> CandidateMutationSpec:
        """Strictly validate a raw candidate specification mapping, rejecting unsafe keys."""
        if not isinstance(raw, dict):
            raise CandidateSchemaError("Candidate spec must be a mapping.")
        allowed_top = {
            "schema_version",
            "candidate_id",
            "mutations",
            "rationale",
            "resource_limits",
        }
        unknown_top = set(raw) - allowed_top
        if unknown_top:
            raise CandidateSchemaError(
                f"Rejected unsupported/unsafe candidate spec keys: {sorted(unknown_top)}"
            )
        limits_raw = raw.get("resource_limits", {})
        if not isinstance(limits_raw, dict):
            raise CandidateSchemaError("resource_limits must be a mapping.")
        limits = CandidateResourceLimits(**limits_raw)
        return cls(
            schema_version=int(raw.get("schema_version", CANDIDATE_SCHEMA_VERSION)),
            candidate_id=str(raw.get("candidate_id", "")),
            mutations=dict(raw.get("mutations", {})),
            rationale=str(raw.get("rationale", "")),
            resource_limits=limits,
        )


def _reject_if_forbidden_key(key: str) -> None:
    if not isinstance(key, str) or not key:
        raise CandidateSchemaError(f"Mutation key must be a non-empty string, got {key!r}.")
    lowered = key.lower()
    parts = lowered.split(".")
    if parts[0] in FORBIDDEN_TOP_LEVEL_KEYS or lowered in FORBIDDEN_TOP_LEVEL_KEYS:
        raise CandidateSchemaError(
            f"Mutation key {key!r} touches forbidden evaluator/split/code/promotion domain."
        )
    if key in ALLOWED_MUTATION_FIELDS:
        return
    for fragment in FORBIDDEN_KEY_FRAGMENTS:
        if fragment in lowered:
            raise CandidateSchemaError(
                f"Mutation key {key!r} matches forbidden safety fragment {fragment!r}."
            )
    raise CandidateSchemaError(
        f"Unknown mutation key {key!r}; allowed={sorted(ALLOWED_MUTATION_FIELDS)}."
    )


def _validate_single_value(key: str, value: Any) -> float | int | str | bool:
    if key in ALLOWED_NUMERIC_BOUNDS:
        bound = ALLOWED_NUMERIC_BOUNDS[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CandidateSchemaError(
                f"Numeric mutation {key!r} rejects non-numeric value {value!r}."
            )
        fval = float(value)
        if not math.isfinite(fval):
            raise CandidateSchemaError(f"Numeric mutation {key!r} must be finite, got {value!r}.")
        if bound.is_int and not fval.is_integer():
            raise CandidateSchemaError(
                f"Integer mutation {key!r} requires whole number, got {value!r}."
            )
        if fval < bound.min_value or fval > bound.max_value:
            raise CandidateSchemaError(
                f"Out-of-bounds mutation {key!r}={value!r}; "
                f"allowed=[{bound.min_value}, {bound.max_value}]."
            )
        return int(fval) if bound.is_int else fval

    choices = ALLOWED_CHOICE_VALUES[key]
    if isinstance(choices[0], bool):
        if not isinstance(value, bool):
            raise CandidateSchemaError(f"Boolean mutation {key!r} requires bool, got {value!r}.")
        return value
    if isinstance(value, bool) or value not in choices:
        raise CandidateSchemaError(f"Unsupported choice for {key!r}: {value!r}; allowed={choices}.")
    return str(value)


def validate_mutation_dict(mutations: dict[str, Any]) -> dict[str, float | int | str | bool]:
    """Validate every mutation key and value against the M7 whitelist and hard bounds."""
    validated: dict[str, float | int | str | bool] = {}
    for key, value in mutations.items():
        _reject_if_forbidden_key(key)
        validated[key] = _validate_single_value(key, value)
    return validated


def _incumbent_config_hash(config: LearnerConfig) -> str:
    canonical = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_current_field(config: LearnerConfig, key: str) -> Any:
    if key == "learner.kind":
        return config.kind
    if key == "learner.learning_rate":
        return config.learning_rate
    if key == "learner.discount":
        return config.discount
    if key == "learner.epsilon":
        return config.epsilon
    if key == "modules.memory_enabled":
        return config.memory is not None
    if key == "modules.prediction_enabled":
        return config.prediction is not None
    if key.startswith("learner.snn."):
        attr = key.removeprefix("learner.snn.")
        return getattr(config.snn, attr) if config.snn is not None else None
    if key.startswith("learner.plasticity."):
        attr = key.removeprefix("learner.plasticity.")
        return getattr(config.plasticity, attr) if config.plasticity is not None else None
    if key.startswith("learner.exploration."):
        attr = key.removeprefix("learner.exploration.")
        return getattr(config.exploration, attr) if config.exploration is not None else None
    if key.startswith("learner.memory."):
        attr = key.removeprefix("learner.memory.")
        return getattr(config.memory, attr) if config.memory is not None else None
    if key.startswith("learner.meta."):
        attr = key.removeprefix("learner.meta.")
        return getattr(config.meta, attr) if config.meta is not None else None
    raise CandidateSchemaError(f"Unhandled field path {key!r}.")


def _replace_section(section: Any, updates: dict[str, Any]) -> Any:
    return replace(section, **updates)


def apply_candidate_mutation(
    incumbent: LearnerConfig,
    spec: CandidateMutationSpec,
) -> tuple[LearnerConfig, dict[str, dict[str, Any]]]:
    """Apply validated mutations to a frozen incumbent without mutating the incumbent."""
    validated = validate_mutation_dict(spec.mutations)

    kind: LearnerKind = str(validated.get("learner.kind", incumbent.kind))  # type: ignore[assignment]
    lr = float(validated.get("learner.learning_rate", incumbent.learning_rate))
    discount = float(validated.get("learner.discount", incumbent.discount))
    epsilon = float(validated.get("learner.epsilon", incumbent.epsilon))

    is_snn = kind.startswith("snn_")
    snn_keys = [k for k in validated if k.startswith("learner.snn.")]
    if snn_keys and not is_snn:
        raise CandidateSchemaError(f"Cannot apply SNN parameters {snn_keys} to {kind!r}.")
    snn_cfg: SNNConfig | None = (incumbent.snn or SNNConfig()) if is_snn else None
    if snn_cfg is not None and snn_keys:
        snn_updates: dict[str, Any] = {
            k.removeprefix("learner.snn."): validated[k] for k in snn_keys
        }
        snn_cfg = _replace_section(snn_cfg, snn_updates)

    plast_keys = [k for k in validated if k.startswith("learner.plasticity.")]
    if plast_keys and not is_snn:
        raise CandidateSchemaError(f"Cannot apply plasticity parameters {plast_keys} to {kind!r}.")
    plast_cfg = incumbent.plasticity
    if is_snn:
        target_rule: PlasticityRule = (
            "stdp" if kind == "snn_stdp" else ("rstdp" if kind == "snn_rstdp" else "fixed")
        )
        base_plast = plast_cfg or PlasticityConfig(
            rule=target_rule, enabled=(target_rule != "fixed")
        )
        if kind in ("snn_stdp", "snn_rstdp") and base_plast.rule != target_rule:
            base_plast = replace(base_plast, rule=target_rule, enabled=True)
        elif kind in ("snn_fixed", "snn_surrogate"):
            base_plast = replace(base_plast, rule="fixed", enabled=False)
        plast_updates: dict[str, Any] = {
            k.removeprefix("learner.plasticity."): validated[k] for k in plast_keys
        }
        plast_cfg = _replace_section(base_plast, plast_updates)
    else:
        plast_cfg = None

    expl_keys = [k for k in validated if k.startswith("learner.exploration.")]
    expl_cfg = incumbent.exploration
    if expl_keys:
        if not is_snn:
            raise CandidateSchemaError(
                f"Cannot apply exploration parameters {expl_keys} to {kind!r}."
            )
        expl_updates: dict[str, Any] = {
            k.removeprefix("learner.exploration."): validated[k] for k in expl_keys
        }
        expl_cfg = _replace_section(expl_cfg or ExplorationConfig(), expl_updates)

    mem_enabled = validated.get("modules.memory_enabled", incumbent.memory is not None)
    mem_keys = [k for k in validated if k.startswith("learner.memory.")]
    mem_cfg: MemoryConfig | None
    if mem_enabled:
        mem_updates: dict[str, Any] = {
            k.removeprefix("learner.memory."): validated[k] for k in mem_keys
        }
        mem_cfg = _replace_section(incumbent.memory or MemoryConfig(), mem_updates)
    else:
        if mem_keys:
            raise CandidateSchemaError("Cannot mutate learner.memory.* while memory is disabled.")
        mem_cfg = None

    pred_enabled = validated.get("modules.prediction_enabled", incumbent.prediction is not None)
    if pred_enabled and not is_snn:
        raise CandidateSchemaError(f"Prediction head requires an SNN learner, got {kind!r}.")
    pred_cfg: PredictionConfig | None = (
        (incumbent.prediction or PredictionConfig()) if pred_enabled else None
    )

    meta_keys = [k for k in validated if k.startswith("learner.meta.")]
    meta_cfg = incumbent.meta
    if meta_keys:
        base_meta = meta_cfg or MetaControllerConfig(enabled=False)
        meta_updates: dict[str, Any] = {
            k.removeprefix("learner.meta."): validated[k] for k in meta_keys
        }
        if meta_updates.get("enabled", base_meta.enabled) and not base_meta.bounds:
            low_lr = max(1e-5, round(lr * 0.5, 6))
            high_lr = min(1.0, round(max(lr * 2.0, low_lr + 0.01), 6))
            step_lr = min(high_lr - low_lr, max(1e-4, round(lr * 0.25, 6)))
            meta_updates["bounds"] = (MetaBound("learning_rate", low_lr, high_lr, step_lr),)
        meta_cfg = _replace_section(base_meta, meta_updates)

    try:
        candidate = LearnerConfig(
            kind=kind,
            learning_rate=lr,
            discount=discount,
            epsilon=epsilon,
            snn=snn_cfg,
            plasticity=plast_cfg,
            prediction=pred_cfg,
            exploration=expl_cfg,
            memory=mem_cfg,
            meta=meta_cfg,
        )
    except ValueError as exc:
        raise CandidateSchemaError(f"Invalid candidate LearnerConfig combination: {exc}") from exc

    diff = {
        key: {
            "before": _read_current_field(incumbent, key),
            "after": validated[key],
        }
        for key in sorted(validated)
    }
    return candidate, diff


@dataclass(frozen=True)
class CandidateManifest:
    """Versioned immutable provenance record for a candidate evaluation artifact set."""

    schema_version: int
    candidate_id: str
    parent_incumbent_hash: str
    candidate_config_hash: str
    mutation_diff: dict[str, dict[str, Any]]
    bounds_check_passed: bool
    bounds_check_notes: tuple[str, ...]
    seeds: dict[str, int]
    resource_limits: dict[str, Any]
    evaluation_version: str
    artifact_paths: dict[str, str]
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate manifest to plain YAML/JSON-compatible mapping."""
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "parent_incumbent_hash": self.parent_incumbent_hash,
            "candidate_config_hash": self.candidate_config_hash,
            "mutation_diff": self.mutation_diff,
            "bounds_check_passed": self.bounds_check_passed,
            "bounds_check_notes": list(self.bounds_check_notes),
            "seeds": dict(self.seeds),
            "resource_limits": dict(self.resource_limits),
            "evaluation_version": self.evaluation_version,
            "artifact_paths": dict(self.artifact_paths),
            "rationale": self.rationale,
        }

    def save_yaml(self, path: str | Path) -> Path:
        """Persist candidate manifest cleanly in UTF-8 LF YAML."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8", newline="\n"
        )
        return target


def build_candidate_manifest(
    incumbent: LearnerConfig,
    spec: CandidateMutationSpec,
    *,
    seeds: dict[str, int],
    artifact_paths: dict[str, str] | None = None,
) -> tuple[LearnerConfig, CandidateManifest]:
    """Validate candidate spec against frozen incumbent and create its versioned manifest."""
    candidate_cfg, diff = apply_candidate_mutation(incumbent, spec)
    notes = tuple(f"{k}: verified within M7 schema bounds" for k in sorted(diff))
    manifest = CandidateManifest(
        schema_version=CANDIDATE_SCHEMA_VERSION,
        candidate_id=spec.candidate_id,
        parent_incumbent_hash=_incumbent_config_hash(incumbent),
        candidate_config_hash=_incumbent_config_hash(candidate_cfg),
        mutation_diff=diff,
        bounds_check_passed=True,
        bounds_check_notes=notes,
        seeds=dict(seeds),
        resource_limits=asdict(spec.resource_limits),
        evaluation_version=EVALUATION_VERSION,
        artifact_paths=dict(artifact_paths or {}),
        rationale=spec.rationale,
    )
    return candidate_cfg, manifest


class CandidateIsolationError(RuntimeError):
    """Raised when candidate execution violates isolation, checksum, or resource boundaries."""


_SAFE_OS_ENV_KEYS: tuple[str, ...] = (
    "COMSPEC",
    "LANG",
    "LC_ALL",
    "PATH",
    "PATHEXT",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "VIRTUAL_ENV",
    "WINDIR",
)


def learner_config_from_dict(raw: dict[str, Any]) -> LearnerConfig:
    """Reconstruct a validated LearnerConfig from a plain dictionary."""
    kwargs: dict[str, Any] = dict(raw)
    if kwargs.get("snn") is not None:
        kwargs["snn"] = SNNConfig(**kwargs["snn"])
    if kwargs.get("plasticity") is not None:
        kwargs["plasticity"] = PlasticityConfig(**kwargs["plasticity"])
    if kwargs.get("prediction") is not None:
        kwargs["prediction"] = PredictionConfig(**kwargs["prediction"])
    if kwargs.get("exploration") is not None:
        kwargs["exploration"] = ExplorationConfig(**kwargs["exploration"])
    if kwargs.get("memory") is not None:
        kwargs["memory"] = MemoryConfig(**kwargs["memory"])
    if kwargs.get("meta") is not None:
        meta_raw = dict(kwargs["meta"])
        if meta_raw.get("bounds") is not None:
            meta_raw["bounds"] = tuple(MetaBound(**b) for b in meta_raw["bounds"])
        kwargs["meta"] = MetaControllerConfig(**meta_raw)
    return LearnerConfig(**kwargs)


def count_learner_parameters(learner: Policy) -> int:
    """Count learnable/stored numerical state entries for budget and complexity tracking."""
    if isinstance(learner, SNNQLearner):
        return sum(int(p.numel()) for p in learner.network.parameters())
    if isinstance(learner, LinearRateLearner):
        return sum(len(row) for row in learner._weights)
    if isinstance(learner, TabularQLearner):
        return sum(len(row) for row in learner._q_table.values())
    return 0


def save_policy_checkpoint(
    learner: Policy,
    config: LearnerConfig,
    base_path: str | Path,
) -> Path:
    """Serialize policy weights/tables without arbitrary pickle payloads."""
    target = Path(base_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(learner, SNNQLearner):
        pt_path = target.with_suffix(".pt")
        learner.save(pt_path)
        return pt_path
    json_path = target.with_suffix(".json")
    payload: dict[str, Any]
    if isinstance(learner, LinearRateLearner):
        payload = {
            "schema_version": 1,
            "kind": config.kind,
            "observation_dim": learner.observation_dim,
            "action_count": learner.action_count,
            "learning_rate": learner.learning_rate,
            "discount": learner.discount,
            "epsilon": learner.epsilon,
            "weights": learner._weights,
        }
    elif isinstance(learner, TabularQLearner):
        payload = {
            "schema_version": 1,
            "kind": config.kind,
            "action_count": learner.action_count,
            "learning_rate": learner.learning_rate,
            "discount": learner.discount,
            "epsilon": learner.epsilon,
            "q_table": [[list(k), list(v)] for k, v in learner._q_table.items()],
        }
    elif isinstance(learner, RandomPolicy):
        payload = {
            "schema_version": 1,
            "kind": "random",
            "action_count": learner.action_count,
        }
    else:
        raise CandidateIsolationError(f"Unsupported learner type for checkpoint: {type(learner)}")
    json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8", newline="\n")
    return json_path


def load_policy_checkpoint(path: str | Path, expected_config: LearnerConfig) -> Policy:
    """Restore an inference-only Policy from a verified checkpoint."""
    ckpt = Path(path)
    if not ckpt.is_file():
        raise CandidateIsolationError(f"Missing candidate checkpoint: {ckpt}")
    if expected_config.kind.startswith("snn_"):
        if ckpt.suffix != ".pt":
            raise CandidateIsolationError(f"Expected .pt checkpoint for {expected_config.kind}.")
        learner = SNNQLearner.load(ckpt)
        if expected_config.snn is not None and learner.network.config != expected_config.snn:
            raise CandidateIsolationError("Loaded SNN checkpoint config does not match manifest.")
        for name, tensor in learner.network.state_dict().items():
            if not bool(torch.isfinite(tensor).all().item()):
                raise CandidateIsolationError(f"Non-finite weights detected in {name}.")
        learner.reset_episode()
        return learner

    if ckpt.suffix != ".json":
        raise CandidateIsolationError(f"Expected .json checkpoint for {expected_config.kind}.")
    payload = json.loads(ckpt.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", -1)) != 1 or payload.get("kind") != expected_config.kind:
        raise CandidateIsolationError("Candidate checkpoint kind/version mismatch.")
    if expected_config.kind == "linear_rate":
        weights = payload["weights"]
        if not isinstance(weights, list) or not all(
            isinstance(row, list) and all(math.isfinite(float(w)) for w in row) for row in weights
        ):
            raise CandidateIsolationError("Invalid or non-finite linear_rate weights.")
        policy = LinearRateLearner(
            observation_dim=int(payload["observation_dim"]),
            action_count=int(payload["action_count"]),
            learning_rate=float(payload["learning_rate"]),
            discount=float(payload["discount"]),
            epsilon=float(payload["epsilon"]),
            seed=0,
        )
        policy._weights = [[float(w) for w in row] for row in weights]
        return policy
    if expected_config.kind == "tabular_q":
        q_policy = TabularQLearner(
            action_count=int(payload["action_count"]),
            learning_rate=float(payload["learning_rate"]),
            discount=float(payload["discount"]),
            epsilon=float(payload["epsilon"]),
            seed=0,
        )
        for state_key, q_vals in payload["q_table"]:
            vals = [float(v) for v in q_vals]
            if not all(math.isfinite(v) for v in vals):
                raise CandidateIsolationError("Non-finite tabular_q entry detected.")
            q_policy._q_table[tuple(float(x) for x in state_key)] = vals
        return q_policy
    if expected_config.kind == "random":
        return RandomPolicy(action_count=int(payload["action_count"]), seed=0)
    raise CandidateIsolationError(f"Unsupported checkpoint kind: {expected_config.kind!r}")


def build_isolated_worker_env(workspace_dir: Path) -> dict[str, str]:
    """Construct a credential-free, proxy-blocked OS environment for candidate workers."""
    tmp_dir = (workspace_dir / "tmp").resolve()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {}
    for key in _SAFE_OS_ENV_KEYS:
        if key in os.environ:
            env[key] = os.environ[key]
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_py = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_py}" if existing_py else repo_root
    env["HOME"] = str(tmp_dir)
    env["USERPROFILE"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMPDIR"] = str(tmp_dir)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["NEUROGENESIS_ISOLATED_WORKER"] = "1"
    env["NEUROGENESIS_NETWORK_DISABLED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["HTTP_PROXY"] = "http://127.0.0.1:0"
    env["HTTPS_PROXY"] = "http://127.0.0.1:0"
    env["NO_PROXY"] = ""
    return env


def _verify_worker_outputs(out_dir: Path, limits: CandidateResourceLimits) -> dict[str, Any]:
    checksums_path = out_dir / "worker_checksums.sha256"
    report_path = out_dir / "worker_report.json"
    if not checksums_path.is_file() or not report_path.is_file():
        raise CandidateIsolationError("Candidate worker did not produce required report/checksums.")

    resolved_root = out_dir.resolve()
    total_bytes = 0
    recorded: dict[str, str] = {}
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        target = (out_dir / rel).resolve()
        if resolved_root not in target.parents or not target.is_file():
            raise CandidateIsolationError(f"Invalid or escaping artifact path: {rel!r}")
        if file_sha256(target) != digest:
            raise CandidateIsolationError(f"Checksum mismatch on candidate artifact {rel!r}.")
        recorded[rel] = digest
        total_bytes += target.stat().st_size

    if total_bytes > limits.max_artifact_bytes:
        raise CandidateIsolationError(
            f"Candidate artifacts ({total_bytes} B) exceed limit ({limits.max_artifact_bytes} B)."
        )
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    if int(report.get("total_env_steps", 0)) > limits.max_total_env_steps:
        raise CandidateIsolationError("Candidate worker reported env steps above hard limit.")
    if float(report.get("wall_clock_sec", 0.0)) > limits.max_wall_clock_sec:
        raise CandidateIsolationError("Candidate worker wall-clock exceeded hard limit.")
    return report


def _serialize_train_tasks(tasks: tuple[TaskSpec, ...]) -> list[dict[str, Any]]:
    return [
        {
            "task_id": t.task_id,
            "environment": {
                "width": t.environment.width,
                "height": t.environment.height,
                "max_steps": t.environment.max_steps,
                "start": list(t.environment.start),
                "goal": list(t.environment.goal),
                "obstacles": [list(o) for o in t.environment.obstacles],
                "step_penalty": t.environment.step_penalty,
                "goal_reward": t.environment.goal_reward,
            },
        }
        for t in tasks
    ]


def run_candidate_worker_isolated(
    *,
    candidate_id: str,
    candidate_cfg: LearnerConfig,
    train_tasks: tuple[TaskSpec, ...],
    seed: int,
    episodes_per_phase: int,
    limits: CandidateResourceLimits,
    workspace_dir: Path,
    protected_paths: Sequence[Path] = (),
) -> tuple[Path, dict[str, Any]]:
    """Run candidate training in a scrubbed, network-disabled isolated subprocess."""
    workspace = workspace_dir.resolve()
    input_dir = workspace / "input"
    out_dir = workspace / "outputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    job_path = input_dir / "job.json"
    if job_path.exists():
        job_path.chmod(0o644)
    job_payload = {
        "schema_version": 1,
        "split": "train",
        "candidate_id": candidate_id,
        "candidate_config": asdict(candidate_cfg),
        "expected_config_hash": _incumbent_config_hash(candidate_cfg),
        "seed": seed,
        "episodes_per_phase": episodes_per_phase,
        "train_tasks": _serialize_train_tasks(train_tasks),
        "resource_limits": asdict(limits),
    }
    job_path.write_text(json.dumps(job_payload, indent=2), encoding="utf-8", newline="\n")
    job_path.chmod(0o444)

    repo_root = Path(__file__).resolve().parent.parent
    default_protected = [
        repo_root / "neurogenesis" / "evolution.py",
        repo_root / "neurogenesis" / "evolution_worker.py",
        repo_root / "neurogenesis" / "experiments" / "continual.py",
    ]
    watch_paths = [p for p in (*default_protected, *protected_paths) if p.exists()]
    before_hashes = {p: file_sha256(p) for p in watch_paths}

    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "neurogenesis.evolution_worker",
                "--job",
                str(job_path),
                "--out",
                str(out_dir),
            ],
            cwd=str(workspace),
            env=build_isolated_worker_env(workspace),
            capture_output=True,
            text=True,
            timeout=limits.max_wall_clock_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise CandidateIsolationError(
            f"Candidate {candidate_id!r} exceeded timeout ({limits.max_wall_clock_sec}s)."
        ) from exc

    for path, pre_hash in before_hashes.items():
        if file_sha256(path) != pre_hash:
            raise CandidateIsolationError(f"Protected file modified during candidate run: {path}")
    if proc.returncode != 0:
        raise CandidateIsolationError(
            f"Candidate worker exited with code {proc.returncode}: {proc.stderr.strip()}"
        )
    report = _verify_worker_outputs(out_dir, limits)
    return out_dir, report


@dataclass(frozen=True)
class CandidateEvaluationResult:
    """Independent held-out evaluation result computed outside the candidate workspace."""

    candidate_id: str
    candidate_config_hash: str
    parent_incumbent_hash: str
    evaluation_version: str
    seed: int
    average_final_return: float
    average_final_completion: float
    mean_forgetting: float
    mean_zero_shot_transfer: float
    mean_transfer_vs_scratch: float
    heldout_unseen_return: float
    heldout_unseen_completion: float
    random_completion_floor: float
    incumbent_final_return: float
    incumbent_final_completion: float
    incumbent_heldout_unseen_completion: float
    delta_return_vs_incumbent: float
    delta_completion_vs_incumbent: float
    delta_completion_vs_random: float
    wall_clock_sec: float
    incumbent_wall_clock_sec: float
    total_env_steps: int
    parameter_count: int
    incumbent_parameter_count: int
    transition_digest: str
    manifest_path: str
    evaluation_path: str
    isolation_verified: bool
    tests_passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics to JSON-compatible mapping."""
        return asdict(self)


def score_worker_outputs_independently(
    *,
    outputs_dir: Path,
    learner_cfg: LearnerConfig,
    train_tasks: tuple[TaskSpec, ...],
    heldout_tasks: tuple[TaskSpec, ...],
    seed: int,
    eval_episodes: int,
    limits: CandidateResourceLimits | None = None,
) -> dict[str, Any]:
    """Compute held-out test metrics strictly from verified candidate checkpoints."""
    active_limits = limits or CandidateResourceLimits()
    report = _verify_worker_outputs(outputs_dir, active_limits)
    if str(report.get("config_hash", "")) != _incumbent_config_hash(learner_cfg):
        raise CandidateIsolationError("Worker config hash does not match expected LearnerConfig.")
    ckpt_map: dict[str, str] = dict(report["checkpoint_paths"])

    k = len(train_tasks)
    checkpoints: list[Policy] = []
    for p in range(k + 1):
        rel = ckpt_map[f"phase_{p}"]
        checkpoints.append(load_policy_checkpoint(outputs_dir / rel, learner_cfg))

    return_matrix: list[list[float]] = []
    completion_matrix: list[list[float]] = []
    for policy in checkpoints:
        r_row: list[float] = []
        c_row: list[float] = []
        for task in train_tasks:
            ret, comp = _evaluate_task(policy, task, base_seed=seed, eval_episodes=eval_episodes)
            r_row.append(ret)
            c_row.append(comp)
        return_matrix.append(r_row)
        completion_matrix.append(c_row)

    scratch_returns: list[float] = [return_matrix[1][0]]
    for j in range(1, k):
        s_policy = load_policy_checkpoint(outputs_dir / ckpt_map[f"scratch_{j}"], learner_cfg)
        s_ret, _ = _evaluate_task(
            s_policy, train_tasks[j], base_seed=seed, eval_episodes=eval_episodes
        )
        scratch_returns.append(s_ret)

    metrics = compute_continual_metrics(
        return_matrix, completion_matrix, scratch_returns, train_tasks
    )
    final_policy = checkpoints[-1]
    unseen_returns: list[float] = []
    unseen_completions: list[float] = []
    for task in heldout_tasks:
        ret, comp = _evaluate_task(final_policy, task, base_seed=seed, eval_episodes=eval_episodes)
        unseen_returns.append(ret)
        unseen_completions.append(comp)

    return {
        "metrics": metrics,
        "heldout_unseen_return": round(sum(unseen_returns) / len(unseen_returns), 6),
        "heldout_unseen_completion": round(sum(unseen_completions) / len(unseen_completions), 6),
        "wall_clock_sec": float(report["wall_clock_sec"]),
        "total_env_steps": int(report["total_env_steps"]),
        "parameter_count": int(report["parameter_count"]),
        "transition_digest": str(report["transition_digest"]),
    }


def evaluate_candidate_isolated(
    *,
    incumbent: LearnerConfig,
    spec: CandidateMutationSpec,
    evolution_root: Path,
    seed: int = 101,
    heldout_seed: int = 9000,
    episodes_per_phase: int = 10,
    eval_episodes: int = 3,
    train_tasks: tuple[TaskSpec, ...] | None = None,
    heldout_tasks: tuple[TaskSpec, ...] | None = None,
    incumbent_scores: dict[str, Any] | None = None,
    protected_paths: Sequence[Path] = (),
    tests_passed: bool = True,
) -> CandidateEvaluationResult:
    """Execute candidate in isolation, score independently, and compare vs frozen incumbent."""
    active_train_tasks = train_tasks or default_continual_tasks()
    active_heldout_tasks = heldout_tasks or tuple(
        g.task_spec for g in generate_heldout_eval_tasks(3, base_seed=heldout_seed, split="test")
    )
    train_sigs = {task_signature(t.environment) for t in active_train_tasks}
    train_ids = {t.task_id for t in active_train_tasks}
    for ht in active_heldout_tasks:
        if ht.task_id in train_ids or task_signature(ht.environment) in train_sigs:
            raise CandidateIsolationError(f"Held-out task {ht.task_id!r} overlaps training tasks.")

    workspace_dir = evolution_root / "workspaces" / f"{spec.candidate_id}-seed{seed}"
    eval_dir = evolution_root / "evaluations" / f"{spec.candidate_id}-seed{seed}"
    eval_dir.mkdir(parents=True, exist_ok=True)

    seeds = {
        "train_seed": seed,
        "heldout_eval_seed": heldout_seed,
        "worker_seed": derive_seed(seed, "train", "continual_learner"),
    }
    manifest_path = eval_dir / "candidate_manifest.yaml"
    eval_path = eval_dir / "independent_evaluation.json"
    candidate_cfg, manifest = build_candidate_manifest(
        incumbent,
        spec,
        seeds=seeds,
        artifact_paths={
            "workspace_dir": str(workspace_dir),
            "manifest_path": str(manifest_path),
            "evaluation_path": str(eval_path),
        },
    )
    manifest.save_yaml(manifest_path)

    cand_out_dir, _ = run_candidate_worker_isolated(
        candidate_id=spec.candidate_id,
        candidate_cfg=candidate_cfg,
        train_tasks=active_train_tasks,
        seed=seed,
        episodes_per_phase=episodes_per_phase,
        limits=spec.resource_limits,
        workspace_dir=workspace_dir,
        protected_paths=protected_paths,
    )
    cand_scores = score_worker_outputs_independently(
        outputs_dir=cand_out_dir,
        learner_cfg=candidate_cfg,
        train_tasks=active_train_tasks,
        heldout_tasks=active_heldout_tasks,
        seed=seed,
        eval_episodes=eval_episodes,
        limits=spec.resource_limits,
    )

    resolved_inc_scores = incumbent_scores
    if resolved_inc_scores is None:
        inc_ws = (
            evolution_root
            / "workspaces"
            / f"incumbent-{_incumbent_config_hash(incumbent)[:8]}-seed{seed}"
        )
        inc_out, _ = run_candidate_worker_isolated(
            candidate_id="frozen-incumbent",
            candidate_cfg=incumbent,
            train_tasks=active_train_tasks,
            seed=seed,
            episodes_per_phase=episodes_per_phase,
            limits=spec.resource_limits,
            workspace_dir=inc_ws,
            protected_paths=protected_paths,
        )
        resolved_inc_scores = score_worker_outputs_independently(
            outputs_dir=inc_out,
            learner_cfg=incumbent,
            train_tasks=active_train_tasks,
            heldout_tasks=active_heldout_tasks,
            seed=seed,
            eval_episodes=eval_episodes,
            limits=spec.resource_limits,
        )

    random_policy = RandomPolicy(action_count=4, seed=derive_seed(seed, "test", "random_floor"))
    rand_comps = [
        _evaluate_task(random_policy, t, base_seed=seed, eval_episodes=eval_episodes)[1]
        for t in active_train_tasks
    ]
    random_floor = round(sum(rand_comps) / len(rand_comps), 6)

    cm = cand_scores["metrics"]
    im = resolved_inc_scores["metrics"]
    result = CandidateEvaluationResult(
        candidate_id=spec.candidate_id,
        candidate_config_hash=manifest.candidate_config_hash,
        parent_incumbent_hash=manifest.parent_incumbent_hash,
        evaluation_version=EVALUATION_VERSION,
        seed=seed,
        average_final_return=float(cm["average_final_return"]),
        average_final_completion=float(cm["average_final_completion"]),
        mean_forgetting=float(cm["mean_forgetting"]),
        mean_zero_shot_transfer=float(cm["mean_zero_shot_transfer"]),
        mean_transfer_vs_scratch=float(cm["mean_transfer_vs_scratch"]),
        heldout_unseen_return=float(cand_scores["heldout_unseen_return"]),
        heldout_unseen_completion=float(cand_scores["heldout_unseen_completion"]),
        random_completion_floor=random_floor,
        incumbent_final_return=float(im["average_final_return"]),
        incumbent_final_completion=float(im["average_final_completion"]),
        incumbent_heldout_unseen_completion=float(resolved_inc_scores["heldout_unseen_completion"]),
        delta_return_vs_incumbent=round(
            float(cm["average_final_return"]) - float(im["average_final_return"]), 6
        ),
        delta_completion_vs_incumbent=round(
            float(cm["average_final_completion"]) - float(im["average_final_completion"]), 6
        ),
        delta_completion_vs_random=round(float(cm["average_final_completion"]) - random_floor, 6),
        wall_clock_sec=float(cand_scores["wall_clock_sec"]),
        incumbent_wall_clock_sec=float(resolved_inc_scores["wall_clock_sec"]),
        total_env_steps=int(cand_scores["total_env_steps"]),
        parameter_count=int(cand_scores["parameter_count"]),
        incumbent_parameter_count=int(resolved_inc_scores["parameter_count"]),
        transition_digest=str(cand_scores["transition_digest"]),
        manifest_path=str(manifest_path),
        evaluation_path=str(eval_path),
        isolation_verified=True,
        tests_passed=tests_passed,
    )
    eval_path.write_text(
        json.dumps(
            {
                **result.to_dict(),
                "evaluated_at_utc": datetime.now(UTC).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result


class PromotionWorkflowError(RuntimeError):
    """Raised on invalid promotion, auto-promotion attempt, or rollback violation."""


@dataclass(frozen=True)
class RegressionGateConfig:
    """Thresholds gating whether an evaluated candidate may be marked 'proposed'."""

    require_isolation_verified: bool = True
    require_tests_passed: bool = True
    require_provenance_captured: bool = True
    require_beat_random_floor: bool = True
    min_completion_delta_vs_incumbent: float = 0.0
    min_return_delta_vs_incumbent: float = -0.05
    min_heldout_unseen_completion_delta: float = -0.05
    max_wall_clock_ratio: float = 3.0
    max_parameter_ratio: float = 8.0


@dataclass(frozen=True)
class GateCheckResult:
    """Outcome of regression and baseline gates (can only emit 'proposed' or 'rejected')."""

    candidate_id: str
    passed: bool
    outcome_status: Literal["proposed", "rejected"]
    checks: dict[str, bool]
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate outcome to plain mapping."""
        return {
            "candidate_id": self.candidate_id,
            "passed": self.passed,
            "outcome_status": self.outcome_status,
            "checks": dict(self.checks),
            "failure_reasons": list(self.failure_reasons),
        }


def evaluate_regression_gates(
    evaluation: CandidateEvaluationResult,
    gates: RegressionGateConfig | None = None,
) -> GateCheckResult:
    """Check tests, isolation, provenance, baselines, and regressions for a candidate."""
    cfg = gates or RegressionGateConfig()
    provenance_ok = (
        len(evaluation.candidate_config_hash) == 64
        and len(evaluation.parent_incumbent_hash) == 64
        and Path(evaluation.manifest_path).is_file()
        and Path(evaluation.evaluation_path).is_file()
    )
    inc_wc = max(evaluation.incumbent_wall_clock_sec, 0.05)
    inc_params = max(1, evaluation.incumbent_parameter_count)
    unseen_delta = (
        evaluation.heldout_unseen_completion - evaluation.incumbent_heldout_unseen_completion
    )

    checks = {
        "isolation_verified": (not cfg.require_isolation_verified) or evaluation.isolation_verified,
        "tests_passed": (not cfg.require_tests_passed) or evaluation.tests_passed,
        "provenance_captured": (not cfg.require_provenance_captured) or provenance_ok,
        "beats_random_floor": (not cfg.require_beat_random_floor)
        or (evaluation.delta_completion_vs_random > 0.0),
        "completion_non_regression": evaluation.delta_completion_vs_incumbent
        >= cfg.min_completion_delta_vs_incumbent,
        "return_non_regression": evaluation.delta_return_vs_incumbent
        >= cfg.min_return_delta_vs_incumbent,
        "heldout_unseen_non_regression": unseen_delta >= cfg.min_heldout_unseen_completion_delta,
        "wall_clock_budget": (evaluation.wall_clock_sec / inc_wc) <= cfg.max_wall_clock_ratio,
        "parameter_budget": (evaluation.parameter_count / inc_params) <= cfg.max_parameter_ratio,
    }
    failures = tuple(name for name, ok in checks.items() if not ok)
    passed = not failures
    return GateCheckResult(
        candidate_id=evaluation.candidate_id,
        passed=passed,
        outcome_status="proposed" if passed else "rejected",
        checks=checks,
        failure_reasons=failures,
    )


def initialize_promotion_ledger(
    ledger_path: str | Path,
    *,
    incumbent_id: str,
    incumbent_config: LearnerConfig,
) -> dict[str, Any]:
    """Create or load the immutable-by-candidate promotion/rejection/rollback ledger."""
    path = Path(ledger_path)
    if path.is_file():
        return dict(yaml.safe_load(path.read_text(encoding="utf-8")))
    ledger: dict[str, Any] = {
        "schema_version": 1,
        "active_incumbent_id": incumbent_id,
        "active_incumbent_hash": _incumbent_config_hash(incumbent_config),
        "records": [],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(ledger, sort_keys=False), encoding="utf-8", newline="\n")
    return ledger


def _save_ledger(path: Path, ledger: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(ledger, sort_keys=False), encoding="utf-8", newline="\n")


def record_candidate_evaluation(
    ledger_path: str | Path,
    *,
    evaluation: CandidateEvaluationResult,
    gate_result: GateCheckResult,
) -> dict[str, Any]:
    """Record a candidate as 'proposed' or 'rejected'; NEVER modifies active incumbent."""
    path = Path(ledger_path)
    if not path.is_file():
        raise PromotionWorkflowError(f"Promotion ledger does not exist: {path}")
    ledger: dict[str, Any] = dict(yaml.safe_load(path.read_text(encoding="utf-8")))
    if evaluation.parent_incumbent_hash != ledger["active_incumbent_hash"]:
        raise PromotionWorkflowError(
            "Candidate parent_incumbent_hash does not match active incumbent."
        )
    status = gate_result.outcome_status
    if status == "proposed" and not gate_result.passed:
        raise PromotionWorkflowError("Failed gate cannot be recorded as 'proposed'.")
    event = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "candidate_id": evaluation.candidate_id,
        "candidate_config_hash": evaluation.candidate_config_hash,
        "parent_incumbent_id": ledger["active_incumbent_id"],
        "parent_incumbent_hash": evaluation.parent_incumbent_hash,
        "status": status,
        "manifest_path": evaluation.manifest_path,
        "evaluation_path": evaluation.evaluation_path,
        "delta_return_vs_incumbent": evaluation.delta_return_vs_incumbent,
        "delta_completion_vs_incumbent": evaluation.delta_completion_vs_incumbent,
        "gate_checks": dict(gate_result.checks),
        "failure_reasons": list(gate_result.failure_reasons),
    }
    ledger["records"].append(event)
    _save_ledger(path, ledger)
    return event


def _validate_human_actor(actor_id: str) -> str:
    cleaned = actor_id.strip()
    if not cleaned:
        raise PromotionWorkflowError("Human owner/reviewer identifier must be non-empty.")
    lowered = cleaned.lower()
    if any(
        lowered.startswith(prefix)
        for prefix in ("auto", "system", "agent", "bot", "controller", "worker")
    ):
        raise PromotionWorkflowError(
            f"Automated actor {actor_id!r} cannot approve or rollback promotion."
        )
    return cleaned


def _latest_candidate_record(ledger: dict[str, Any], candidate_id: str) -> dict[str, Any] | None:
    for rec in reversed(ledger.get("records", [])):
        if rec.get("candidate_id") == candidate_id:
            return dict(rec)
    return None


def approve_candidate_promotion(
    ledger_path: str | Path,
    *,
    candidate_id: str,
    owner_id: str,
    approval_phrase: str,
    approval_note: str,
) -> dict[str, Any]:
    """Promote a 'proposed' candidate ONLY with explicit human owner approval."""
    human = _validate_human_actor(owner_id)
    if approval_phrase != "APPROVE_PROMOTION":
        raise PromotionWorkflowError("Explicit approval_phrase='APPROVE_PROMOTION' is required.")
    if not approval_note.strip():
        raise PromotionWorkflowError("approval_note must be non-empty.")

    path = Path(ledger_path)
    ledger: dict[str, Any] = dict(yaml.safe_load(path.read_text(encoding="utf-8")))
    latest = _latest_candidate_record(ledger, candidate_id)
    if latest is None:
        raise PromotionWorkflowError(f"Unknown candidate_id {candidate_id!r} in promotion ledger.")
    if latest.get("status") != "proposed":
        raise PromotionWorkflowError(
            f"Candidate {candidate_id!r} has status={latest.get('status')!r}; "
            "only 'proposed' candidates can be promoted."
        )

    prev_id = str(ledger["active_incumbent_id"])
    prev_hash = str(ledger["active_incumbent_hash"])
    new_hash = str(latest["candidate_config_hash"])
    event = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "candidate_id": candidate_id,
        "candidate_config_hash": new_hash,
        "previous_incumbent_id": prev_id,
        "previous_incumbent_hash": prev_hash,
        "status": "promoted",
        "owner_id": human,
        "approval_note": approval_note.strip(),
        "manifest_path": latest["manifest_path"],
        "evaluation_path": latest["evaluation_path"],
    }
    ledger["active_incumbent_id"] = candidate_id
    ledger["active_incumbent_hash"] = new_hash
    ledger["records"].append(event)
    _save_ledger(path, ledger)
    return event


def reject_candidate(
    ledger_path: str | Path,
    *,
    candidate_id: str,
    reviewer_id: str,
    reason: str,
) -> dict[str, Any]:
    """Manually reject a candidate without modifying the active incumbent."""
    human = _validate_human_actor(reviewer_id)
    if not reason.strip():
        raise PromotionWorkflowError("Rejection reason must be non-empty.")
    path = Path(ledger_path)
    ledger: dict[str, Any] = dict(yaml.safe_load(path.read_text(encoding="utf-8")))
    latest = _latest_candidate_record(ledger, candidate_id)
    if latest is None:
        raise PromotionWorkflowError(f"Unknown candidate_id {candidate_id!r} in promotion ledger.")
    event = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "candidate_id": candidate_id,
        "candidate_config_hash": latest["candidate_config_hash"],
        "parent_incumbent_id": ledger["active_incumbent_id"],
        "parent_incumbent_hash": ledger["active_incumbent_hash"],
        "status": "rejected",
        "reviewer_id": human,
        "reason": reason.strip(),
    }
    ledger["records"].append(event)
    _save_ledger(path, ledger)
    return event


def rollback_incumbent(
    ledger_path: str | Path,
    *,
    owner_id: str,
    reason: str,
) -> dict[str, Any]:
    """Roll back active incumbent to previous incumbent with an append-only audit entry."""
    human = _validate_human_actor(owner_id)
    if not reason.strip():
        raise PromotionWorkflowError("Rollback reason must be non-empty.")
    path = Path(ledger_path)
    ledger: dict[str, Any] = dict(yaml.safe_load(path.read_text(encoding="utf-8")))
    promoted = [r for r in ledger.get("records", []) if r.get("status") == "promoted"]
    if not promoted:
        raise PromotionWorkflowError("No promoted incumbent record exists to roll back.")
    last_promo = promoted[-1]
    if ledger["active_incumbent_hash"] != last_promo["candidate_config_hash"]:
        raise PromotionWorkflowError("Active incumbent is not the latest promoted candidate.")

    restored_id = str(last_promo["previous_incumbent_id"])
    restored_hash = str(last_promo["previous_incumbent_hash"])
    event = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "status": "rolled_back",
        "owner_id": human,
        "reason": reason.strip(),
        "reverted_candidate_id": ledger["active_incumbent_id"],
        "reverted_candidate_hash": ledger["active_incumbent_hash"],
        "restored_incumbent_id": restored_id,
        "restored_incumbent_hash": restored_hash,
    }
    ledger["active_incumbent_id"] = restored_id
    ledger["active_incumbent_hash"] = restored_hash
    ledger["records"].append(event)
    _save_ledger(path, ledger)
    return event
