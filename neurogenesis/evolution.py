"""M7 controlled candidate mutation schema, bounds validation, and versioned manifests (T070)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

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
