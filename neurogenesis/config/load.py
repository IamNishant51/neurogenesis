"""Load and validate ExperimentConfig from YAML or JSON files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from neurogenesis.config.schema import (
    EnvironmentConfig,
    ExperimentConfig,
    ExplorationConfig,
    LearnerConfig,
    MemoryConfig,
    MetaBound,
    MetaControllerConfig,
    PlasticityConfig,
    PredictionConfig,
    SNNConfig,
    TaskContextConfig,
)


def _as_coord(raw: Any, label: str) -> tuple[int, int]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{label} must be a 2-element [x, y] coordinate.")
    return (int(raw[0]), int(raw[1]))


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML or JSON file."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config file {cfg_path}, got {type(raw).__name__}.")

    env_raw = raw.get("environment", {})
    if not isinstance(env_raw, dict):
        raise ValueError("environment section must be a mapping.")
    env_kwargs: dict[str, Any] = dict(env_raw)
    if "start" in env_kwargs:
        env_kwargs["start"] = _as_coord(env_kwargs["start"], "environment.start")
    if "goal" in env_kwargs:
        env_kwargs["goal"] = _as_coord(env_kwargs["goal"], "environment.goal")
    if "obstacles" in env_kwargs:
        obs_raw = env_kwargs["obstacles"]
        if not isinstance(obs_raw, list):
            raise ValueError("environment.obstacles must be a list of [x, y] pairs.")
        env_kwargs["obstacles"] = tuple(_as_coord(o, "environment.obstacle") for o in obs_raw)
    if "distractor_cell" in env_kwargs and env_kwargs["distractor_cell"] is not None:
        env_kwargs["distractor_cell"] = _as_coord(
            env_kwargs["distractor_cell"], "environment.distractor_cell"
        )

    learner_raw = raw.get("learner", {})
    if not isinstance(learner_raw, dict):
        raise ValueError("learner section must be a mapping.")
    learner_kwargs: dict[str, Any] = dict(learner_raw)
    if "snn" in learner_kwargs and learner_kwargs["snn"] is not None:
        if not isinstance(learner_kwargs["snn"], dict):
            raise ValueError("learner.snn section must be a mapping.")
        learner_kwargs["snn"] = SNNConfig(**learner_kwargs["snn"])
    if "plasticity" in learner_kwargs and learner_kwargs["plasticity"] is not None:
        if not isinstance(learner_kwargs["plasticity"], dict):
            raise ValueError("learner.plasticity section must be a mapping.")
        learner_kwargs["plasticity"] = PlasticityConfig(**learner_kwargs["plasticity"])
    if "prediction" in learner_kwargs and learner_kwargs["prediction"] is not None:
        if not isinstance(learner_kwargs["prediction"], dict):
            raise ValueError("learner.prediction section must be a mapping.")
        learner_kwargs["prediction"] = PredictionConfig(**learner_kwargs["prediction"])
    if "exploration" in learner_kwargs and learner_kwargs["exploration"] is not None:
        if not isinstance(learner_kwargs["exploration"], dict):
            raise ValueError("learner.exploration section must be a mapping.")
        learner_kwargs["exploration"] = ExplorationConfig(**learner_kwargs["exploration"])
    if "memory" in learner_kwargs and learner_kwargs["memory"] is not None:
        if not isinstance(learner_kwargs["memory"], dict):
            raise ValueError("learner.memory section must be a mapping.")
        learner_kwargs["memory"] = MemoryConfig(**learner_kwargs["memory"])
    if "meta" in learner_kwargs and learner_kwargs["meta"] is not None:
        meta_raw = learner_kwargs["meta"]
        if not isinstance(meta_raw, dict):
            raise ValueError("learner.meta section must be a mapping.")
        meta_kwargs = dict(meta_raw)
        if "bounds" in meta_kwargs and meta_kwargs["bounds"] is not None:
            raw_bounds = meta_kwargs["bounds"]
            if not isinstance(raw_bounds, list):
                raise ValueError("learner.meta.bounds must be a list of mappings.")
            meta_kwargs["bounds"] = tuple(MetaBound(**b) for b in raw_bounds)
        learner_kwargs["meta"] = MetaControllerConfig(**meta_kwargs)
    if "context" in learner_kwargs and learner_kwargs["context"] is not None:
        if not isinstance(learner_kwargs["context"], dict):
            raise ValueError("learner.context section must be a mapping.")
        learner_kwargs["context"] = TaskContextConfig(**learner_kwargs["context"])

    return ExperimentConfig(
        schema_version=int(raw.get("schema_version", 1)),
        experiment_id=str(raw.get("experiment_id", "EXP-0000-smoke")),
        seed=int(raw.get("seed", 42)),
        split=raw.get("split", "train"),
        episodes=int(raw.get("episodes", 20)),
        output_dir=str(raw.get("output_dir", "artifacts")),
        environment=EnvironmentConfig(**env_kwargs),
        learner=LearnerConfig(**learner_kwargs),
    )
