"""Isolated subprocess worker for M7 candidate training on training split only (T071)."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import socket
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from neurogenesis.config.schema import EnvironmentConfig
from neurogenesis.environments.gridworld import GridWorld
from neurogenesis.experiments.continual import TaskSpec, _train_phase
from neurogenesis.experiments.manifest import file_sha256
from neurogenesis.experiments.seeds import derive_seed, set_global_seeds
from neurogenesis.learners.baselines import build_learner
from neurogenesis.memory import EpisodicMemory, ReplaySampler
from neurogenesis.meta import MetaController


def _disable_network_sockets() -> None:
    """Block socket creation inside the isolated candidate worker process."""

    def _blocked(*args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        raise PermissionError("Network access is disabled inside isolated M7 candidate worker.")

    socket.socket = _blocked  # type: ignore[assignment,misc]
    socket.create_connection = _blocked


def _apply_posix_rlimits(max_wall_clock_sec: float, max_memory_mb: int) -> None:
    """Apply OS CPU/address-space resource limits on POSIX platforms."""
    if sys.platform == "win32":
        return
    try:
        import resource
    except ImportError:
        return
    setrlimit = getattr(resource, "setrlimit", None)
    rlimit_cpu = getattr(resource, "RLIMIT_CPU", None)
    rlimit_as = getattr(resource, "RLIMIT_AS", None)
    if setrlimit is None:
        return
    cpu_sec = max(1, int(max_wall_clock_sec) + 2)
    mem_bytes = int(max_memory_mb) * 1024 * 1024
    if rlimit_cpu is not None:
        with contextlib.suppress(OSError, ValueError):
            setrlimit(rlimit_cpu, (cpu_sec, cpu_sec))
    if rlimit_as is not None:
        with contextlib.suppress(OSError, ValueError):
            setrlimit(rlimit_as, (mem_bytes, mem_bytes))


def _write_worker_checksums(out_dir: Path) -> None:
    checksums_path = out_dir / "worker_checksums.sha256"
    lines: list[str] = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path == checksums_path:
            continue
        lines.append(f"{file_sha256(path)}  {path.relative_to(out_dir).as_posix()}")
    checksums_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    """Execute training-only candidate phases in an isolated workspace and save checkpoints."""
    parser = argparse.ArgumentParser(description="Isolated M7 candidate training worker.")
    parser.add_argument("--job", required=True, help="Path to read-only job.json specification.")
    parser.add_argument("--out", required=True, help="Candidate-only output directory.")
    args = parser.parse_args(argv)

    if os.environ.get("NEUROGENESIS_ISOLATED_WORKER") != "1":
        raise PermissionError("Worker must run with NEUROGENESIS_ISOLATED_WORKER=1.")
    if os.environ.get("NEUROGENESIS_NETWORK_DISABLED") != "1":
        raise PermissionError("Worker must run with NEUROGENESIS_NETWORK_DISABLED=1.")

    _disable_network_sockets()

    # Lazy local imports from neurogenesis.evolution to avoid circular import before socket block.
    from neurogenesis.evolution import (
        _incumbent_config_hash,
        count_learner_parameters,
        learner_config_from_dict,
        save_policy_checkpoint,
    )

    job_raw = json.loads(Path(args.job).read_text(encoding="utf-8"))
    if job_raw.get("split") != "train":
        raise PermissionError("Candidate worker strictly rejects non-train splits.")

    max_wall_clock_sec = float(job_raw["resource_limits"]["max_wall_clock_sec"])
    max_memory_mb = int(job_raw["resource_limits"]["max_memory_mb"])
    max_total_env_steps = int(job_raw["resource_limits"]["max_total_env_steps"])
    _apply_posix_rlimits(max_wall_clock_sec, max_memory_mb)

    learner_cfg = learner_config_from_dict(job_raw["candidate_config"])
    expected_hash = str(job_raw["expected_config_hash"])
    if _incumbent_config_hash(learner_cfg) != expected_hash:
        raise ValueError("Candidate job config hash mismatch.")

    seed = int(job_raw["seed"])
    episodes_per_phase = int(job_raw["episodes_per_phase"])
    train_tasks = tuple(
        TaskSpec(
            task_id=str(item["task_id"]),
            environment=EnvironmentConfig(
                width=int(item["environment"]["width"]),
                height=int(item["environment"]["height"]),
                max_steps=int(item["environment"]["max_steps"]),
                start=tuple(item["environment"]["start"]),
                goal=tuple(item["environment"]["goal"]),
                obstacles=tuple(tuple(o) for o in item["environment"]["obstacles"]),
                step_penalty=float(item["environment"]["step_penalty"]),
                goal_reward=float(item["environment"]["goal_reward"]),
            ),
        )
        for item in job_raw["train_tasks"]
    )

    probe_env = GridWorld(train_tasks[0].environment, split="train", seed=0)
    obs_dim = probe_env.observation_dim
    action_count = probe_env.action_count

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    set_global_seeds(seed, "train")
    learner = build_learner(
        learner_cfg,
        observation_dim=obs_dim,
        action_count=action_count,
        seed=derive_seed(seed, "train", "continual_learner"),
    )
    meta_controller = (
        MetaController(learner_cfg, split="train")
        if learner_cfg.meta is not None and learner_cfg.meta.enabled
        else None
    )
    replay_steps_cfg = learner_cfg.memory.replay_steps if learner_cfg.memory is not None else 0
    memory = (
        EpisodicMemory(
            learner_cfg.memory,
            seed=derive_seed(seed, "train", "continual_memory"),
        )
        if learner_cfg.memory is not None
        else None
    )
    replay_sampler = (
        ReplaySampler(
            learner_cfg.memory.replay_policy,
            seed=derive_seed(seed, "train", "continual_replay"),
        )
        if learner_cfg.memory is not None
        else None
    )

    transition_hasher = hashlib.sha256()
    checkpoint_paths: dict[str, str] = {}
    ckpt_p0 = out_dir / "checkpoint_p0.ckpt"
    saved_p0 = save_policy_checkpoint(learner, learner_cfg, ckpt_p0)
    checkpoint_paths["phase_0"] = saved_p0.name

    total_env_steps = 0
    total_replay_executed = 0
    for phase_idx, task in enumerate(train_tasks, start=1):
        steps, replays = _train_phase(
            learner,
            task,
            base_seed=seed,
            episodes=episodes_per_phase,
            memory=memory,
            replay_sampler=replay_sampler,
            replay_steps_per_step=replay_steps_cfg,
            step_offset=total_env_steps,
            episode_offset=(phase_idx - 1) * episodes_per_phase,
            meta_controller=meta_controller,
            transition_hasher=transition_hasher,
        )
        total_env_steps += steps
        total_replay_executed += replays
        if total_env_steps > max_total_env_steps:
            raise RuntimeError(
                f"Worker exceeded max_total_env_steps ({total_env_steps} > {max_total_env_steps})."
            )
        ckpt_p = save_policy_checkpoint(learner, learner_cfg, out_dir / f"checkpoint_p{phase_idx}")
        checkpoint_paths[f"phase_{phase_idx}"] = ckpt_p.name

    # Train matched from-scratch checkpoints on tasks 1..K-1 for independent transfer calculation.
    for j in range(1, len(train_tasks)):
        scratch_seed = derive_seed(seed, "train", f"scratch_{train_tasks[j].task_id}")
        scratch_learner = build_learner(
            learner_cfg,
            observation_dim=obs_dim,
            action_count=action_count,
            seed=scratch_seed,
        )
        scratch_mem = (
            EpisodicMemory(
                learner_cfg.memory,
                seed=derive_seed(scratch_seed, "train", "scratch_mem"),
            )
            if learner_cfg.memory is not None
            else None
        )
        scratch_sampler = (
            ReplaySampler(
                learner_cfg.memory.replay_policy,
                seed=derive_seed(scratch_seed, "train", "scratch_replay"),
            )
            if learner_cfg.memory is not None
            else None
        )
        scratch_meta = (
            MetaController(learner_cfg, split="train")
            if learner_cfg.meta is not None and learner_cfg.meta.enabled
            else None
        )
        s_steps, _ = _train_phase(
            scratch_learner,
            train_tasks[j],
            base_seed=scratch_seed,
            episodes=episodes_per_phase,
            memory=scratch_mem,
            replay_sampler=scratch_sampler,
            replay_steps_per_step=replay_steps_cfg,
            step_offset=0,
            episode_offset=0,
            meta_controller=scratch_meta,
            transition_hasher=None,
        )
        total_env_steps += s_steps
        if total_env_steps > max_total_env_steps:
            raise RuntimeError(
                f"Worker exceeded max_total_env_steps ({total_env_steps} > {max_total_env_steps})."
            )
        ckpt_s = save_policy_checkpoint(
            scratch_learner, learner_cfg, out_dir / f"checkpoint_scratch_{j}"
        )
        checkpoint_paths[f"scratch_{j}"] = ckpt_s.name

    wall_clock_sec = round(time.perf_counter() - t0, 6)
    report = {
        "schema_version": 1,
        "candidate_id": str(job_raw["candidate_id"]),
        "config_hash": expected_hash,
        "seed": seed,
        "episodes_per_phase": episodes_per_phase,
        "total_env_steps": total_env_steps,
        "total_replay_executed": total_replay_executed,
        "memory_count": len(memory) if memory is not None else 0,
        "meta_change_count": len(meta_controller.change_log) if meta_controller is not None else 0,
        "parameter_count": count_learner_parameters(learner),
        "wall_clock_sec": wall_clock_sec,
        "transition_digest": transition_hasher.hexdigest(),
        "network_blocked": True,
        "checkpoint_paths": checkpoint_paths,
        "learner_config": asdict(learner_cfg),
    }
    (out_dir / "worker_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n"
    )
    _write_worker_checksums(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
