"""Deterministic experiment runner and artifact bundle writer for M0."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from neurogenesis.config.schema import (
    EnvironmentConfig,
    ExperimentConfig,
    SplitName,
    TaskContextConfig,
)
from neurogenesis.environments.gridworld import GridWorld
from neurogenesis.experiments.diagnostics import SNNDiagnosticsRecorder
from neurogenesis.experiments.manifest import (
    StructuredLogger,
    build_run_manifest,
    file_sha256,
)
from neurogenesis.experiments.seeds import derive_seed, set_global_seeds
from neurogenesis.learners.baselines import (
    LinearRateLearner,
    Policy,
    augment_observation_with_task,
    build_learner,
)
from neurogenesis.learners.prediction import NextStatePredictor, Transition
from neurogenesis.learners.snn import SNNQLearner
from neurogenesis.memory import (
    SUPPORTED_ENV_VERSION,
    EpisodicMemory,
    MemoryRecord,
    ReplaySampler,
    disabled_memory_stats,
)
from neurogenesis.meta import MetaController


@dataclass(frozen=True)
class RunSummary:
    """Summary returned by a completed experiment run."""

    run_id: str
    experiment_id: str
    artifact_dir: Path
    config_hash: str
    seed: int
    git_commit: str
    episodes: int
    mean_return: float
    completion_rate: float
    mean_steps: float
    transition_digest: str
    spike_train_digest: str | None = None
    heldout_val_prediction_mse: float | None = None
    heldout_test_prediction_mse: float | None = None
    mean_intrinsic_reward: float = 0.0
    total_intrinsic_reward: float = 0.0
    state_coverage: float = 0.0
    distractor_visit_rate: float = 0.0
    memory_count: int = 0
    memory_bytes_stored: int = 0
    replay_steps: int = 0
    meta_change_count: int = 0


def _apply_replay_transition(
    learner: Policy,
    record: MemoryRecord,
    *,
    context: TaskContextConfig | None = None,
    task_index: int | None = None,
) -> float:
    """Apply a single replay update without perturbing online episode state."""
    obs = augment_observation_with_task(record.observation, context, task_index)
    next_obs = augment_observation_with_task(record.next_observation, context, task_index)
    head_index = task_index if (context is not None and context.mode == "task_head") else None
    if isinstance(learner, SNNQLearner):
        return learner.observe_replay(
            obs,
            record.action,
            record.reward,
            next_obs,
            record.terminated,
            task_index=head_index,
        )
    if isinstance(learner, LinearRateLearner):
        return learner.observe(
            obs,
            record.action,
            record.reward,
            next_obs,
            record.terminated,
            task_index=head_index,
        )
    return learner.observe(
        obs,
        record.action,
        record.reward,
        next_obs,
        record.terminated,
    )


def collect_split_transitions(
    env_config: EnvironmentConfig,
    base_seed: int,
    split: SplitName,
    episodes: int,
) -> list[Transition]:
    """Collect seed-isolated exploratory transitions for a single split namespace."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unsupported split: {split!r}")
    if episodes < 1:
        raise ValueError("episodes must be >= 1.")
    env_seed = derive_seed(base_seed, split, "prediction_env")
    policy_seed = derive_seed(base_seed, split, "prediction_policy")
    env = GridWorld(env_config, split=split, seed=env_seed)
    rng = random.Random(policy_seed)
    transitions: list[Transition] = []
    for _ in range(episodes):
        obs = env.reset()
        while True:
            action = rng.randrange(env.action_count)
            step = env.step(action)
            transitions.append((obs, action, step.observation))
            obs = step.observation
            if step.terminated or step.truncated:
                break
    return transitions


def evaluate_heldout_prediction(
    predictor: NextStatePredictor,
    env_config: EnvironmentConfig,
    base_seed: int,
    *,
    eval_episodes: int | None = None,
) -> dict[str, float]:
    """Evaluate predictor MSE strictly on seed-isolated held-out val and test splits."""
    episodes = eval_episodes if eval_episodes is not None else predictor.config.eval_episodes
    val_transitions = collect_split_transitions(env_config, base_seed, "val", episodes)
    test_transitions = collect_split_transitions(env_config, base_seed, "test", episodes)
    return {
        "heldout_val_prediction_mse": round(predictor.evaluate_transitions(val_transitions), 6),
        "heldout_test_prediction_mse": round(predictor.evaluate_transitions(test_transitions), 6),
    }


def _write_checksums(artifact_dir: Path) -> Path:
    checksums_path = artifact_dir / "checksums.sha256"
    lines: list[str] = []
    for file_path in sorted(artifact_dir.rglob("*")):
        if not file_path.is_file() or file_path == checksums_path:
            continue
        rel = file_path.relative_to(artifact_dir).as_posix()
        lines.append(f"{file_sha256(file_path)}  {rel}")
    checksums_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return checksums_path


def run_experiment(
    config: ExperimentConfig,
    *,
    run_id: str | None = None,
    repo_root: Path | None = None,
) -> RunSummary:
    """Execute a deterministic synthetic run and write the M0 artifact bundle."""
    resolved_run_id = run_id or datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ")
    artifact_dir = Path(config.output_dir) / config.experiment_id / resolved_run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    seeds = set_global_seeds(config.seed, config.split)
    manifest = build_run_manifest(
        run_id=resolved_run_id,
        experiment_id=config.experiment_id,
        split=config.split,
        config_hash=config.config_hash(),
        seeds=seeds,
        repo_root=repo_root,
    )

    (artifact_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False),
        encoding="utf-8",
        newline="\n",
    )
    (artifact_dir / "seeds.json").write_text(
        json.dumps(seeds, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (artifact_dir / "environment.txt").write_text(
        "\n".join(f"{k}={v}" for k, v in sorted(manifest.runtime.items())) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (artifact_dir / "git.txt").write_text(
        f"commit={manifest.git_commit}\ndirty={manifest.git_dirty}\n",
        encoding="utf-8",
        newline="\n",
    )

    env = GridWorld(config.environment, split=config.split, seed=seeds["environment"])
    learner = build_learner(
        config.learner,
        observation_dim=env.observation_dim,
        action_count=env.action_count,
        seed=seeds["learner"],
    )
    diag_recorder = SNNDiagnosticsRecorder(learner) if isinstance(learner, SNNQLearner) else None
    allow_learning = config.split == "train"
    meta_controller = (
        MetaController(config.learner, split=config.split)
        if allow_learning and config.learner.meta is not None and config.learner.meta.enabled
        else None
    )
    memory = (
        EpisodicMemory(
            config.learner.memory,
            seed=derive_seed(config.seed, config.split, "memory"),
        )
        if allow_learning and config.learner.memory is not None
        else None
    )
    replay_sampler = (
        ReplaySampler(
            config.learner.memory.replay_policy,
            seed=derive_seed(config.seed, config.split, "replay"),
        )
        if allow_learning and config.learner.memory is not None
        else None
    )
    global_step = 0
    total_replay_steps = 0

    episode_rows: list[dict[str, Any]] = []
    transition_hasher = hashlib.sha256()
    visited_coords: set[tuple[int, int]] = set()
    total_intrinsic_reward = 0.0
    distractor_visits = 0
    intrinsic_cap_violations = 0
    intrinsic_cap = (
        config.learner.exploration.intrinsic_max if config.learner.exploration is not None else 0.0
    )

    try:
        with StructuredLogger(artifact_dir / "logs" / "events.jsonl") as logger:
            logger.log(
                "run_started",
                run_id=resolved_run_id,
                experiment_id=config.experiment_id,
                seed=config.seed,
                split=config.split,
                learner=config.learner.kind,
            )
            for ep in range(config.episodes):
                obs = env.reset()
                visited_coords.add(env.position)
                learner.reset_episode()
                ep_return = 0.0
                ep_intrinsic = 0.0
                ep_steps = 0
                td_sum = 0.0
                reached_goal = False

                while True:
                    action = learner.act(obs)
                    step = env.step(action)
                    visited_coords.add(env.position)
                    if step.info.get("at_distractor"):
                        distractor_visits += 1
                    td_err = (
                        learner.observe(
                            obs,
                            action,
                            step.reward,
                            step.observation,
                            step.terminated,
                        )
                        if allow_learning
                        else 0.0
                    )
                    if allow_learning:
                        step_int = float(getattr(learner, "last_intrinsic_reward", 0.0))
                        if step_int < -1e-9 or step_int > intrinsic_cap + 1e-9:
                            intrinsic_cap_violations += 1
                        ep_intrinsic += step_int
                        if memory is not None:
                            memory.append(
                                MemoryRecord(
                                    task_id=config.experiment_id,
                                    env_version=SUPPORTED_ENV_VERSION,
                                    split=config.split,
                                    seed=config.seed,
                                    step_index=global_step,
                                    observation=obs,
                                    action=action,
                                    reward=step.reward,
                                    next_observation=step.observation,
                                    terminated=step.terminated,
                                    checkpoint_ref=f"episode:{ep}",
                                )
                            )
                            if replay_sampler is not None and config.learner.memory is not None:
                                active_replay_steps = (
                                    meta_controller.replay_steps
                                    if meta_controller is not None
                                    else config.learner.memory.replay_steps
                                )
                                replay_due = (
                                    global_step + 1
                                ) % config.learner.memory.replay_interval == 0
                                if active_replay_steps > 0 and replay_due:
                                    for replay_rec in replay_sampler.sample(
                                        memory, active_replay_steps
                                    ):
                                        _apply_replay_transition(learner, replay_rec)
                                        total_replay_steps += 1
                    global_step += 1
                    if diag_recorder is not None:
                        diag_recorder.record_step()
                    transition_payload = json.dumps(
                        [
                            ep,
                            ep_steps,
                            obs,
                            action,
                            step.reward,
                            step.observation,
                            step.terminated,
                            step.truncated,
                        ],
                        separators=(",", ":"),
                    )
                    transition_hasher.update(transition_payload.encode("utf-8"))

                    ep_return += step.reward
                    ep_steps += 1
                    td_sum += td_err
                    obs = step.observation
                    if step.terminated:
                        reached_goal = True
                    if step.terminated or step.truncated:
                        break

                total_intrinsic_reward += ep_intrinsic
                mean_td = td_sum / ep_steps if ep_steps > 0 else 0.0
                row: dict[str, Any] = {
                    "episode": ep,
                    "steps": ep_steps,
                    "total_return": round(ep_return, 6),
                    "intrinsic_return": round(ep_intrinsic, 6),
                    "reached_goal": int(reached_goal),
                    "mean_td_error": round(mean_td, 6),
                }
                episode_rows.append(row)
                logger.log("episode_finished", **row)
                if allow_learning and meta_controller is not None:
                    meta_change = meta_controller.record_episode(
                        episode=ep,
                        step_index=global_step,
                        score=ep_return,
                        eval_split=config.split,
                        learner=learner,
                    )
                    if meta_change is not None:
                        logger.log("meta_parameter_updated", **meta_change.to_dict())
                if diag_recorder is not None:
                    diag_recorder.finish_episode(ep)

            mean_return = sum(r["total_return"] for r in episode_rows) / len(episode_rows)
            completion_rate = sum(r["reached_goal"] for r in episode_rows) / len(episode_rows)
            mean_steps = sum(r["steps"] for r in episode_rows) / len(episode_rows)
            total_steps = sum(r["steps"] for r in episode_rows)
            mean_intrinsic_reward = total_intrinsic_reward / total_steps if total_steps > 0 else 0.0
            distractor_visit_rate = distractor_visits / total_steps if total_steps > 0 else 0.0
            noise_seeking_diagnostics = {
                "noise_dim": config.environment.noise_dim,
                "distractor_cell": list(config.environment.distractor_cell)
                if config.environment.distractor_cell is not None
                else None,
                "distractor_visits": distractor_visits,
                "distractor_visit_rate": round(distractor_visit_rate, 6),
                "intrinsic_cap_violations": intrinsic_cap_violations,
                "intrinsic_without_progress": (
                    total_intrinsic_reward > 0.0 and completion_rate == 0.0
                ),
            }
            reachable_cells = config.environment.width * config.environment.height - len(
                config.environment.obstacles
            )
            state_coverage = len(visited_coords) / reachable_cells if reachable_cells > 0 else 0.0
            exploration_strategy = str(
                getattr(
                    learner,
                    "exploration_strategy",
                    "random" if config.learner.kind == "random" else "reward_only",
                )
            )
            transition_digest = transition_hasher.hexdigest()
            spike_train_digest = (
                diag_recorder.write_artifacts(
                    artifact_dir,
                    experiment_id=config.experiment_id,
                    run_id=resolved_run_id,
                    seed=config.seed,
                    split=config.split,
                    learner_kind=config.learner.kind,
                )
                if diag_recorder is not None
                else None
            )

            predictor = getattr(learner, "predictor", None)
            heldout_metrics = (
                evaluate_heldout_prediction(predictor, config.environment, config.seed)
                if isinstance(predictor, NextStatePredictor)
                else {}
            )
            memory_stats = memory.stats() if memory is not None else disabled_memory_stats()
            if memory is not None:
                memory_stats["total_replay_steps"] = total_replay_steps
                memory_stats["replay_ratio"] = (
                    round(total_replay_steps / total_steps, 6) if total_steps > 0 else 0.0
                )

            meta_summary: dict[str, Any] = (
                meta_controller.summary()
                if meta_controller is not None
                else {"enabled": False, "total_changes": 0, "rollbacks": 0, "change_log": []}
            )

            metrics: dict[str, Any] = {
                "experiment_id": config.experiment_id,
                "run_id": resolved_run_id,
                "seed": config.seed,
                "split": config.split,
                "learner": config.learner.kind,
                "exploration_strategy": exploration_strategy,
                "episodes": config.episodes,
                "total_steps": total_steps,
                "mean_return": round(mean_return, 6),
                "completion_rate": round(completion_rate, 6),
                "mean_steps": round(mean_steps, 6),
                "mean_intrinsic_reward": round(mean_intrinsic_reward, 6),
                "total_intrinsic_reward": round(total_intrinsic_reward, 6),
                "unique_states_visited": len(visited_coords),
                "state_coverage": round(state_coverage, 6),
                "distractor_visit_rate": round(distractor_visit_rate, 6),
                "noise_seeking_diagnostics": noise_seeking_diagnostics,
                "memory_stats": memory_stats,
                "meta_summary": meta_summary,
                "transition_digest": transition_digest,
                **heldout_metrics,
            }
            if spike_train_digest is not None:
                metrics["spike_train_digest"] = spike_train_digest
            (artifact_dir / "metrics.json").write_text(
                json.dumps(metrics, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            with (artifact_dir / "metrics_per_episode.csv").open(
                "w", encoding="utf-8", newline=""
            ) as csv_handle:
                writer = csv.DictWriter(
                    csv_handle,
                    fieldnames=[
                        "episode",
                        "steps",
                        "total_return",
                        "intrinsic_return",
                        "reached_goal",
                        "mean_td_error",
                    ],
                )
                writer.writeheader()
                writer.writerows(episode_rows)

            logger.log("run_completed", **metrics)
    except Exception:
        manifest.status = "failed"
        manifest.save_yaml(artifact_dir / "manifest.yaml")
        raise

    manifest.status = "completed"
    manifest.save_yaml(artifact_dir / "manifest.yaml")
    _write_checksums(artifact_dir)

    return RunSummary(
        run_id=resolved_run_id,
        experiment_id=config.experiment_id,
        artifact_dir=artifact_dir,
        config_hash=config.config_hash(),
        seed=config.seed,
        git_commit=manifest.git_commit,
        episodes=config.episodes,
        mean_return=round(mean_return, 6),
        completion_rate=round(completion_rate, 6),
        mean_steps=round(mean_steps, 6),
        transition_digest=transition_digest,
        spike_train_digest=spike_train_digest,
        heldout_val_prediction_mse=heldout_metrics.get("heldout_val_prediction_mse"),
        heldout_test_prediction_mse=heldout_metrics.get("heldout_test_prediction_mse"),
        mean_intrinsic_reward=round(mean_intrinsic_reward, 6),
        total_intrinsic_reward=round(total_intrinsic_reward, 6),
        state_coverage=round(state_coverage, 6),
        distractor_visit_rate=round(distractor_visit_rate, 6),
        memory_count=int(memory_stats["count"]),
        memory_bytes_stored=int(memory_stats["bytes_stored"]),
        replay_steps=total_replay_steps,
        meta_change_count=int(meta_summary["total_changes"]),
    )
