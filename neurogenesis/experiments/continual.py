"""Multi-task continual learning sequence, held-out probe evaluation, and forgetting/transfer."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neurogenesis.config.schema import EnvironmentConfig, LearnerConfig, TaskContextConfig
from neurogenesis.environments.gridworld import GridWorld
from neurogenesis.experiments.manifest import build_run_manifest
from neurogenesis.experiments.runner import _apply_replay_transition, _write_checksums
from neurogenesis.experiments.seeds import derive_seed, set_global_seeds
from neurogenesis.learners.baselines import (
    LinearRateLearner,
    Policy,
    augment_observation_with_task,
    build_learner,
    count_learner_parameters,
)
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
class TaskSpec:
    """Named synthetic task environment variant within a continual sequence."""

    task_id: str
    environment: EnvironmentConfig


@dataclass(frozen=True)
class ContinualRunSummary:
    """Summary metrics and cost statistics for a multi-task continual run."""

    run_id: str
    experiment_id: str
    artifact_dir: Path
    seed: int
    learner_kind: str
    task_ids: tuple[str, ...]
    return_matrix: tuple[tuple[float, ...], ...]
    completion_matrix: tuple[tuple[float, ...], ...]
    scratch_returns: tuple[float, ...]
    average_final_return: float
    average_final_completion: float
    mean_forgetting: float
    mean_transfer_vs_scratch: float
    memory_count: int
    memory_bytes_stored: int
    replay_steps: int
    total_env_steps: int
    wall_clock_sec: float
    transition_digest: str
    meta_change_count: int = 0
    meta_change_log: tuple[dict[str, Any], ...] = ()
    parameter_count: int = 0
    target_shadow_parameter_count: int = 0
    target_sync_count: int = 0


def _set_learner_task_context(
    learner: Policy,
    context: TaskContextConfig | None,
    task_index: int | None,
) -> None:
    if context is None or context.mode != "task_head":
        return
    if task_index is None:
        raise ValueError("task_index is required when TaskContextConfig.mode == 'task_head'.")
    if isinstance(learner, (LinearRateLearner, SNNQLearner)):
        learner.set_task_context(task_index)


def default_continual_tasks() -> tuple[TaskSpec, ...]:
    """Return 3 matched-complexity 5x5 GridWorld task variants with distinct layouts."""
    return (
        TaskSpec(
            task_id="task_a_southeast",
            environment=EnvironmentConfig(
                width=5,
                height=5,
                max_steps=50,
                start=(0, 0),
                goal=(4, 4),
                obstacles=((1, 1), (2, 2), (3, 1)),
            ),
        ),
        TaskSpec(
            task_id="task_b_northeast",
            environment=EnvironmentConfig(
                width=5,
                height=5,
                max_steps=50,
                start=(0, 4),
                goal=(4, 0),
                obstacles=((1, 3), (2, 2), (3, 3)),
            ),
        ),
        TaskSpec(
            task_id="task_c_center_wall",
            environment=EnvironmentConfig(
                width=5,
                height=5,
                max_steps=50,
                start=(0, 2),
                goal=(4, 2),
                obstacles=((2, 0), (2, 1), (2, 2), (2, 3)),
            ),
        ),
    )


def compute_continual_metrics(
    return_matrix: list[list[float]],
    completion_matrix: list[list[float]],
    scratch_returns: list[float],
    tasks: tuple[TaskSpec, ...],
) -> dict[str, Any]:
    """Compute exact retention, forgetting, and transfer metrics from experiments/METRICS.md."""
    k = len(tasks)
    if len(return_matrix) != k + 1 or len(completion_matrix) != k + 1:
        raise ValueError(f"Expected {k + 1} phase rows for {k} tasks.")
    if len(scratch_returns) != k:
        raise ValueError(f"Expected {k} from-scratch baseline returns.")

    final_returns = return_matrix[-1]
    final_completions = completion_matrix[-1]
    per_task_final_return = {tasks[j].task_id: round(final_returns[j], 6) for j in range(k)}
    per_task_final_completion = {tasks[j].task_id: round(final_completions[j], 6) for j in range(k)}
    per_task_forgetting = {
        tasks[j].task_id: round(
            max(return_matrix[p][j] for p in range(j + 1, k)) - final_returns[j], 6
        )
        for j in range(k - 1)
    }
    zero_shot_transfer = {
        tasks[j].task_id: round(return_matrix[j][j] - return_matrix[0][j], 6) for j in range(1, k)
    }
    transfer_vs_scratch = {
        tasks[j].task_id: round(return_matrix[j + 1][j] - scratch_returns[j], 6)
        for j in range(1, k)
    }
    return {
        "average_final_return": round(sum(final_returns) / k, 6),
        "average_final_completion": round(sum(final_completions) / k, 6),
        "mean_forgetting": round(sum(per_task_forgetting.values()) / max(1, k - 1), 6),
        "mean_zero_shot_transfer": round(sum(zero_shot_transfer.values()) / max(1, k - 1), 6),
        "mean_transfer_vs_scratch": round(sum(transfer_vs_scratch.values()) / max(1, k - 1), 6),
        "per_task_final_return": per_task_final_return,
        "per_task_final_completion": per_task_final_completion,
        "per_task_forgetting": per_task_forgetting,
        "zero_shot_transfer": zero_shot_transfer,
        "transfer_vs_scratch": transfer_vs_scratch,
        "scratch_returns": {tasks[j].task_id: round(scratch_returns[j], 6) for j in range(k)},
    }


def _evaluate_task(
    learner: Policy,
    task: TaskSpec,
    *,
    base_seed: int,
    eval_episodes: int,
    context: TaskContextConfig | None = None,
    task_index: int | None = None,
) -> tuple[float, float]:
    """Evaluate a policy on held-out split='test' without updates, memory writes, or RNG drift."""
    _set_learner_task_context(learner, context, task_index)
    env = GridWorld(
        task.environment,
        split="test",
        seed=derive_seed(base_seed, "test", f"continual_env_{task.task_id}"),
    )
    rng_obj = getattr(learner, "_rng", None)
    saved_rng = rng_obj.getstate() if isinstance(rng_obj, random.Random) else None
    if isinstance(rng_obj, random.Random):
        rng_obj.seed(derive_seed(base_seed, "test", f"continual_policy_{task.task_id}"))

    returns: list[float] = []
    completions: list[float] = []
    try:
        for _ in range(eval_episodes):
            obs = env.reset()
            learner.reset_episode()
            ep_return = 0.0
            reached_goal = False
            while True:
                action = learner.act(augment_observation_with_task(obs, context, task_index))
                step = env.step(action)
                ep_return += step.reward
                obs = step.observation
                if step.terminated:
                    reached_goal = True
                if step.terminated or step.truncated:
                    break
            returns.append(ep_return)
            completions.append(1.0 if reached_goal else 0.0)
    finally:
        if isinstance(rng_obj, random.Random) and saved_rng is not None:
            rng_obj.setstate(saved_rng)
    return (
        round(sum(returns) / len(returns), 6),
        round(sum(completions) / len(completions), 6),
    )


def _train_phase(
    learner: Policy,
    task: TaskSpec,
    *,
    base_seed: int,
    episodes: int,
    memory: EpisodicMemory | None,
    replay_sampler: ReplaySampler | None,
    replay_steps_per_step: int,
    step_offset: int,
    episode_offset: int = 0,
    meta_controller: MetaController | None = None,
    transition_hasher: Any | None = None,
    context: TaskContextConfig | None = None,
    task_index_by_id: dict[str, int] | None = None,
) -> tuple[int, int]:
    """Train `learner` on `split='train'` for one task phase and optionally replay."""
    use_context = context is not None and context.mode != "none"
    active_task_index = (
        task_index_by_id[task.task_id] if use_context and task_index_by_id is not None else None
    )
    _set_learner_task_context(learner, context, active_task_index)
    env = GridWorld(
        task.environment,
        split="train",
        seed=derive_seed(base_seed, "train", f"continual_phase_{task.task_id}"),
    )
    env_steps = 0
    replay_executed = 0
    for ep in range(episodes):
        obs = env.reset()
        learner.reset_episode()
        ep_step = 0
        ep_return = 0.0
        while True:
            learner_obs = augment_observation_with_task(obs, context, active_task_index)
            action = learner.act(learner_obs)
            step = env.step(action)
            ep_return += step.reward
            learner_next_obs = augment_observation_with_task(
                step.observation, context, active_task_index
            )
            learner.observe(learner_obs, action, step.reward, learner_next_obs, step.terminated)
            if memory is not None:
                memory.append(
                    MemoryRecord(
                        task_id=task.task_id,
                        env_version=SUPPORTED_ENV_VERSION,
                        split="train",
                        seed=base_seed,
                        step_index=step_offset + env_steps,
                        observation=obs,
                        action=action,
                        reward=step.reward,
                        next_observation=step.observation,
                        terminated=step.terminated,
                        checkpoint_ref=f"{task.task_id}:ep:{ep}",
                    )
                )
                active_replay = (
                    meta_controller.replay_steps
                    if meta_controller is not None
                    else replay_steps_per_step
                )
                replay_due = (step_offset + env_steps + 1) % memory.config.replay_interval == 0
                if replay_sampler is not None and active_replay > 0 and replay_due:
                    for rec in replay_sampler.sample(memory, active_replay):
                        rec_task_index = (
                            task_index_by_id[rec.task_id]
                            if use_context and task_index_by_id is not None
                            else None
                        )
                        _apply_replay_transition(
                            learner,
                            rec,
                            context=context,
                            task_index=rec_task_index,
                        )
                        replay_executed += 1
            if transition_hasher is not None:
                payload = json.dumps(
                    [
                        task.task_id,
                        ep,
                        ep_step,
                        obs,
                        action,
                        step.reward,
                        step.observation,
                        step.terminated,
                        step.truncated,
                    ],
                    separators=(",", ":"),
                )
                transition_hasher.update(payload.encode("utf-8"))
            obs = step.observation
            env_steps += 1
            ep_step += 1
            if step.terminated or step.truncated:
                break
        if meta_controller is not None:
            meta_controller.record_episode(
                episode=episode_offset + ep,
                step_index=step_offset + env_steps,
                score=ep_return,
                eval_split="train",
                learner=learner,
            )
    return env_steps, replay_executed


def run_continual_sequence(
    learner_config: LearnerConfig,
    *,
    experiment_id: str = "EXP-0004-continual",
    seed: int = 101,
    episodes_per_phase: int = 60,
    eval_episodes: int = 10,
    tasks: tuple[TaskSpec, ...] | None = None,
    output_dir: str | Path = "artifacts",
    run_id: str | None = None,
    repo_root: Path | None = None,
) -> ContinualRunSummary:
    """Run sequential training, held-out probes, from-scratch baselines, and artifacts."""
    task_seq = tasks or default_continual_tasks()
    if len(task_seq) < 3:
        raise ValueError("Continual evaluation requires at least 3 sequential tasks.")
    if episodes_per_phase < 1 or eval_episodes < 1:
        raise ValueError("episodes_per_phase and eval_episodes must be >= 1.")

    probe_envs = [GridWorld(t.environment, split="train", seed=0) for t in task_seq]
    obs_dims = {e.observation_dim for e in probe_envs}
    act_counts = {e.action_count for e in probe_envs}
    if len(obs_dims) != 1 or len(act_counts) != 1:
        raise ValueError("All tasks in a continual sequence must share observation/action sizes.")
    obs_dim = next(iter(obs_dims))
    action_count = next(iter(act_counts))
    context_cfg = learner_config.context
    use_context = context_cfg is not None and context_cfg.mode != "none"
    task_index_by_id = {t.task_id: idx for idx, t in enumerate(task_seq)}
    if len(task_index_by_id) != len(task_seq):
        raise ValueError("Continual sequence task_ids must be unique.")
    if context_cfg is not None and use_context and len(task_seq) > context_cfg.num_tasks:
        raise ValueError(
            f"Sequence has {len(task_seq)} tasks, exceeding "
            f"context.num_tasks={context_cfg.num_tasks}."
        )
    effective_obs_dim = (
        obs_dim + context_cfg.num_tasks
        if context_cfg is not None and context_cfg.mode == "onehot_input"
        else obs_dim
    )

    resolved_run_id = run_id or datetime.now(UTC).strftime("continual-%Y%m%dT%H%M%SZ")
    artifact_dir = Path(output_dir) / experiment_id / resolved_run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    seeds = set_global_seeds(seed, "train")
    learner_seed = derive_seed(seed, "train", "continual_learner")
    replay_steps_cfg = learner_config.memory.replay_steps if learner_config.memory else 0
    meta_controller = (
        MetaController(learner_config, split="train")
        if learner_config.meta is not None and learner_config.meta.enabled
        else None
    )

    learner = build_learner(
        learner_config,
        observation_dim=effective_obs_dim,
        action_count=action_count,
        seed=learner_seed,
    )
    memory = (
        EpisodicMemory(
            learner_config.memory,
            seed=derive_seed(seed, "train", "continual_memory"),
        )
        if learner_config.memory is not None
        else None
    )
    replay_sampler = (
        ReplaySampler(
            learner_config.memory.replay_policy,
            seed=derive_seed(seed, "train", "continual_replay"),
        )
        if learner_config.memory is not None
        and (
            replay_steps_cfg > 0
            or (
                meta_controller is not None
                and any(b.parameter == "replay_steps" for b in meta_controller.config.bounds)
            )
        )
        else None
    )

    transition_hasher = hashlib.sha256()
    return_matrix: list[list[float]] = []
    completion_matrix: list[list[float]] = []
    total_env_steps = 0
    total_replay_steps = 0

    t0 = time.perf_counter()

    # Phase 0: untrained baseline across all tasks on held-out split='test'
    p0_eval = [
        _evaluate_task(
            learner,
            task,
            base_seed=seed,
            eval_episodes=eval_episodes,
            context=context_cfg,
            task_index=task_index_by_id[task.task_id] if use_context else None,
        )
        for task in task_seq
    ]
    return_matrix.append([r for r, _ in p0_eval])
    completion_matrix.append([c for _, c in p0_eval])

    for phase_idx, task in enumerate(task_seq):
        phase_env_steps, phase_replay = _train_phase(
            learner,
            task,
            base_seed=seed,
            episodes=episodes_per_phase,
            memory=memory,
            replay_sampler=replay_sampler,
            replay_steps_per_step=replay_steps_cfg,
            step_offset=total_env_steps,
            episode_offset=phase_idx * episodes_per_phase,
            meta_controller=meta_controller,
            transition_hasher=transition_hasher,
            context=context_cfg,
            task_index_by_id=task_index_by_id,
        )
        total_env_steps += phase_env_steps
        total_replay_steps += phase_replay
        phase_eval = [
            _evaluate_task(
                learner,
                eval_task,
                base_seed=seed,
                eval_episodes=eval_episodes,
                context=context_cfg,
                task_index=task_index_by_id[eval_task.task_id] if use_context else None,
            )
            for eval_task in task_seq
        ]
        return_matrix.append([r for r, _ in phase_eval])
        completion_matrix.append([c for _, c in phase_eval])
        if phase_idx == 0 and isinstance(learner, SNNQLearner):
            learner.cross_phase0_boundary()

    wall_clock_sec = round(time.perf_counter() - t0, 6)

    # Matched from-scratch baselines for each task under the same per-phase budget.
    scratch_returns: list[float] = []
    for task in task_seq:
        set_global_seeds(seed, "train")
        scratch_learner = build_learner(
            learner_config,
            observation_dim=effective_obs_dim,
            action_count=action_count,
            seed=learner_seed,
        )
        scratch_mem = (
            EpisodicMemory(
                learner_config.memory,
                seed=derive_seed(seed, "train", f"scratch_mem_{task.task_id}"),
            )
            if learner_config.memory is not None
            else None
        )
        scratch_meta = (
            MetaController(learner_config, split="train")
            if learner_config.meta is not None and learner_config.meta.enabled
            else None
        )
        scratch_sampler = (
            ReplaySampler(
                learner_config.memory.replay_policy,
                seed=derive_seed(seed, "train", f"scratch_replay_{task.task_id}"),
            )
            if learner_config.memory is not None
            and (
                replay_steps_cfg > 0
                or (
                    scratch_meta is not None
                    and any(b.parameter == "replay_steps" for b in scratch_meta.config.bounds)
                )
            )
            else None
        )
        _train_phase(
            scratch_learner,
            task,
            base_seed=seed,
            episodes=episodes_per_phase,
            memory=scratch_mem,
            replay_sampler=scratch_sampler,
            replay_steps_per_step=replay_steps_cfg,
            step_offset=0,
            meta_controller=scratch_meta,
            context=context_cfg,
            task_index_by_id=task_index_by_id,
        )
        scratch_ret, _ = _evaluate_task(
            scratch_learner,
            task,
            base_seed=seed,
            eval_episodes=eval_episodes,
            context=context_cfg,
            task_index=task_index_by_id[task.task_id] if use_context else None,
        )
        scratch_returns.append(scratch_ret)

    continual_metrics = compute_continual_metrics(
        return_matrix, completion_matrix, scratch_returns, task_seq
    )
    memory_stats = memory.stats() if memory is not None else disabled_memory_stats()
    if memory is not None:
        memory_stats["total_replay_steps"] = total_replay_steps
        memory_stats["replay_ratio"] = (
            round(total_replay_steps / total_env_steps, 6) if total_env_steps > 0 else 0.0
        )

    meta_summary: dict[str, Any] = (
        meta_controller.summary()
        if meta_controller is not None
        else {"enabled": False, "total_changes": 0, "rollbacks": 0, "change_log": []}
    )
    parameter_count = count_learner_parameters(learner)
    target_shadow_parameter_count = int(getattr(learner, "target_shadow_parameter_count", 0))
    target_sync_count = int(getattr(learner, "target_sync_count", 0))
    transition_digest = transition_hasher.hexdigest()
    metrics_payload: dict[str, Any] = {
        "experiment_id": experiment_id,
        "run_id": resolved_run_id,
        "seed": seed,
        "learner": learner_config.kind,
        "context_mode": context_cfg.mode if context_cfg is not None else "none",
        "parameter_count": parameter_count,
        "target_shadow_parameter_count": target_shadow_parameter_count,
        "target_sync_count": target_sync_count,
        "episodes_per_phase": episodes_per_phase,
        "eval_episodes": eval_episodes,
        "tasks": [t.task_id for t in task_seq],
        "return_matrix": return_matrix,
        "completion_matrix": completion_matrix,
        "total_env_steps": total_env_steps,
        "total_replay_steps": total_replay_steps,
        "wall_clock_sec": wall_clock_sec,
        "memory_stats": memory_stats,
        "meta_summary": meta_summary,
        "transition_digest": transition_digest,
        **continual_metrics,
    }
    (artifact_dir / "continual_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with (artifact_dir / "return_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["phase", *(t.task_id for t in task_seq)])
        for phase_idx, row_vals in enumerate(return_matrix):
            writer.writerow([phase_idx, *row_vals])

    cfg_hash = hashlib.sha256(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "seed": seed,
                "episodes_per_phase": episodes_per_phase,
                "eval_episodes": eval_episodes,
                "tasks": [t.task_id for t in task_seq],
                "learner": repr(learner_config),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    manifest = build_run_manifest(
        run_id=resolved_run_id,
        experiment_id=experiment_id,
        split="train",
        config_hash=cfg_hash,
        seeds=seeds,
        repo_root=repo_root,
    )
    manifest.status = "completed"
    manifest.save_yaml(artifact_dir / "manifest.yaml")
    _write_checksums(artifact_dir)

    return ContinualRunSummary(
        run_id=resolved_run_id,
        experiment_id=experiment_id,
        artifact_dir=artifact_dir,
        seed=seed,
        learner_kind=learner_config.kind,
        task_ids=tuple(t.task_id for t in task_seq),
        return_matrix=tuple(tuple(row) for row in return_matrix),
        completion_matrix=tuple(tuple(row) for row in completion_matrix),
        scratch_returns=tuple(scratch_returns),
        average_final_return=float(continual_metrics["average_final_return"]),
        average_final_completion=float(continual_metrics["average_final_completion"]),
        mean_forgetting=float(continual_metrics["mean_forgetting"]),
        mean_transfer_vs_scratch=float(continual_metrics["mean_transfer_vs_scratch"]),
        memory_count=int(memory_stats["count"]),
        memory_bytes_stored=int(memory_stats["bytes_stored"]),
        replay_steps=total_replay_steps,
        total_env_steps=total_env_steps,
        wall_clock_sec=wall_clock_sec,
        transition_digest=transition_digest,
        meta_change_count=int(meta_summary["total_changes"]),
        meta_change_log=tuple(meta_summary["change_log"]),
        parameter_count=parameter_count,
        target_shadow_parameter_count=target_shadow_parameter_count,
        target_sync_count=target_sync_count,
    )
