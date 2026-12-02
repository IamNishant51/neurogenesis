"""Run preregistered Phase 2 Task-IL task-context replay experiment (EXP-0008)."""

from __future__ import annotations

import csv
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch
import yaml

from neurogenesis.config import (
    LearnerConfig,
    MemoryConfig,
    SNNConfig,
    TaskContextConfig,
)
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence


def _stat_block(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(values), 6),
        "std": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def _context_variants(
    prefix: str,
    base_kwargs: dict[str, Any],
    *,
    modes: tuple[tuple[str, str], ...],
    replay_memory: MemoryConfig,
) -> list[tuple[str, LearnerConfig]]:
    conditions: list[tuple[str, LearnerConfig]] = []
    for mode_label, mode_value in modes:
        ctx_cfg = TaskContextConfig(
            mode=mode_value,  # type: ignore[arg-type]
            num_tasks=3,
        )
        conditions.append(
            (
                f"{prefix}_{mode_label}_no_memory",
                LearnerConfig(**base_kwargs, context=ctx_cfg, memory=None),
            )
        )
        conditions.append(
            (
                f"{prefix}_{mode_label}_replay_reservoir_balanced",
                LearnerConfig(**base_kwargs, context=ctx_cfg, memory=replay_memory),
            )
        )
    return conditions


def _run_one_seed(args: tuple[str, LearnerConfig, int, int, int, str, str]) -> dict[str, Any]:
    cond_name, learner_cfg, seed, episodes_per_phase, eval_episodes, out_str, root_str = args
    torch.set_num_threads(1)
    tasks = default_continual_tasks()
    summary = run_continual_sequence(
        learner_cfg,
        experiment_id="EXP-0008",
        seed=seed,
        episodes_per_phase=episodes_per_phase,
        eval_episodes=eval_episodes,
        tasks=tasks,
        output_dir=out_str,
        run_id=f"{cond_name}-seed{seed}",
        repo_root=Path(root_str),
    )
    metrics_json = json.loads(
        (summary.artifact_dir / "continual_metrics.json").read_text(encoding="utf-8")
    )
    return {
        "seed": seed,
        "parameter_count": summary.parameter_count,
        "context_mode": str(metrics_json.get("context_mode", "none")),
        "average_final_return": summary.average_final_return,
        "average_final_completion": summary.average_final_completion,
        "mean_forgetting": summary.mean_forgetting,
        "mean_zero_shot_transfer": float(metrics_json["mean_zero_shot_transfer"]),
        "mean_transfer_vs_scratch": summary.mean_transfer_vs_scratch,
        "per_task_final_return": metrics_json["per_task_final_return"],
        "per_task_forgetting": metrics_json["per_task_forgetting"],
        "memory_count": summary.memory_count,
        "memory_bytes_stored": summary.memory_bytes_stored,
        "replay_steps": summary.replay_steps,
        "total_env_steps": summary.total_env_steps,
        "wall_clock_sec": summary.wall_clock_sec,
        "return_matrix": [list(r) for r in summary.return_matrix],
        "completion_matrix": [list(r) for r in summary.completion_matrix],
        "scratch_returns": list(summary.scratch_returns),
        "transition_digest": summary.transition_digest,
    }


def _evaluate_preregistered_criteria(
    aggregates: dict[str, dict[str, Any]],
    repeatability: dict[str, Any],
) -> dict[str, Any]:
    tab_rep = aggregates["tabular_q_onehot_replay_reservoir_balanced"]
    tab_pass = float(tab_rep["average_final_completion"]["mean"]) >= 0.75

    snn_none_rep = aggregates["snn_surrogate_none_replay_reservoir_balanced"]
    snn_candidates = {
        "onehot": (
            aggregates["snn_surrogate_onehot_replay_reservoir_balanced"],
            aggregates["snn_surrogate_onehot_no_memory"],
        ),
        "task_head": (
            aggregates["snn_surrogate_task_head_replay_reservoir_balanced"],
            aggregates["snn_surrogate_task_head_no_memory"],
        ),
    }
    snn_checks: dict[str, dict[str, Any]] = {}
    any_snn_pass = False
    for name, (rep_agg, nomem_agg) in snn_candidates.items():
        comp = float(rep_agg["average_final_completion"]["mean"])
        forget_rep = float(rep_agg["mean_forgetting"]["mean"])
        forget_nomem = float(nomem_agg["mean_forgetting"]["mean"])
        forget_none_rep = float(snn_none_rep["mean_forgetting"]["mean"])
        delta_vs_nomem = round(forget_nomem - forget_rep, 6)
        delta_vs_none_rep = round(forget_none_rep - forget_rep, 6)
        passed = comp >= 0.70 and delta_vs_nomem >= 0.40 and delta_vs_none_rep >= 0.40
        any_snn_pass = any_snn_pass or passed
        snn_checks[name] = {
            "average_final_completion": comp,
            "mean_forgetting": forget_rep,
            "forgetting_reduction_vs_own_no_memory": delta_vs_nomem,
            "forgetting_reduction_vs_none_replay": delta_vs_none_rep,
            "meets_success_criterion": passed,
        }

    repeat_pass = all(bool(entry["identical"]) for entry in repeatability.values())
    overall_supported = tab_pass and any_snn_pass and repeat_pass
    return {
        "tabular_q_onehot_completion_ge_0_75": tab_pass,
        "snn_surrogate_context_replay_checks": snn_checks,
        "repeatability_identical": repeat_pass,
        "overall_h3b_supported": overall_supported,
    }


def main() -> int:
    torch.set_num_threads(1)
    t_batch_start = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    card_path = repo_root / "experiments" / "cards" / "EXP-0008-phase2-task-context-replay.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    if card.get("status") not in ("approved", "complete"):
        raise RuntimeError(
            f"EXP-0008 card status must be 'approved' or 'complete', got {card.get('status')!r}."
        )

    ctrl: dict[str, Any] = {}
    for item in card["controlled_variables"]:
        ctrl.update(item)

    seeds: list[int] = [int(s) for s in card["seeds"]]
    episodes_per_phase = int(ctrl["episodes_per_phase"])
    eval_episodes = int(ctrl["eval_episodes_per_task"])
    discount = float(ctrl["discount"])
    epsilon = float(ctrl["epsilon"])
    capacity = int(ctrl["memory_capacity"])
    eviction = str(ctrl["eviction_policy"])
    replay_policy = str(ctrl["replay_policy"])
    replay_steps = int(ctrl["replay_steps_when_enabled"])
    tasks = default_continual_tasks()

    snn_cfg = SNNConfig(hidden_size=32, num_steps=8, tau_m_ms=20.0, dt_ms=1.0, refractory_ms=2.0)
    replay_mem = MemoryConfig(
        capacity=capacity,
        eviction_policy=eviction,  # type: ignore[arg-type]
        replay_policy=replay_policy,  # type: ignore[arg-type]
        replay_steps=replay_steps,
    )

    conditions: list[tuple[str, LearnerConfig]] = [
        ("random_no_memory", LearnerConfig(kind="random")),
        ("snn_fixed_no_memory", LearnerConfig(kind="snn_fixed", snn=snn_cfg)),
        *_context_variants(
            "tabular_q",
            {
                "kind": "tabular_q",
                "learning_rate": 0.25,
                "discount": discount,
                "epsilon": epsilon,
            },
            modes=(("none", "none"), ("onehot", "onehot_input")),
            replay_memory=replay_mem,
        ),
        *_context_variants(
            "linear_rate",
            {
                "kind": "linear_rate",
                "learning_rate": 0.1,
                "discount": discount,
                "epsilon": epsilon,
            },
            modes=(("none", "none"), ("onehot", "onehot_input"), ("task_head", "task_head")),
            replay_memory=replay_mem,
        ),
        *_context_variants(
            "snn_surrogate",
            {
                "kind": "snn_surrogate",
                "learning_rate": 0.01,
                "discount": discount,
                "epsilon": epsilon,
                "snn": snn_cfg,
            },
            modes=(("none", "none"), ("onehot", "onehot_input"), ("task_head", "task_head")),
            replay_memory=replay_mem,
        ),
    ]

    output_dir = repo_root / "artifacts"
    per_condition_seeds: dict[str, list[dict[str, Any]]] = {}
    aggregates: dict[str, dict[str, Any]] = {}

    with ProcessPoolExecutor(max_workers=len(seeds)) as pool:
        for cond_name, learner_cfg in conditions:
            job_args = [
                (
                    cond_name,
                    learner_cfg,
                    seed,
                    episodes_per_phase,
                    eval_episodes,
                    str(output_dir),
                    str(repo_root),
                )
                for seed in seeds
            ]
            seed_rows = list(pool.map(_run_one_seed, job_args))
            per_condition_seeds[cond_name] = seed_rows
            aggregates[cond_name] = {
                "context_mode": seed_rows[0]["context_mode"],
                "parameter_count": _stat_block([float(r["parameter_count"]) for r in seed_rows]),
                "average_final_return": _stat_block([r["average_final_return"] for r in seed_rows]),
                "average_final_completion": _stat_block(
                    [r["average_final_completion"] for r in seed_rows]
                ),
                "mean_forgetting": _stat_block([r["mean_forgetting"] for r in seed_rows]),
                "mean_zero_shot_transfer": _stat_block(
                    [r["mean_zero_shot_transfer"] for r in seed_rows]
                ),
                "mean_transfer_vs_scratch": _stat_block(
                    [r["mean_transfer_vs_scratch"] for r in seed_rows]
                ),
                "memory_bytes_stored": _stat_block(
                    [float(r["memory_bytes_stored"]) for r in seed_rows]
                ),
                "replay_steps": _stat_block([float(r["replay_steps"]) for r in seed_rows]),
                "total_env_steps": _stat_block([float(r["total_env_steps"]) for r in seed_rows]),
                "wall_clock_sec": _stat_block([float(r["wall_clock_sec"]) for r in seed_rows]),
            }
            agg = aggregates[cond_name]
            print(
                f"[EXP-0008] {cond_name}: params={agg['parameter_count']['mean']:.0f}, "
                f"ret={agg['average_final_return']['mean']:.4f}, "
                f"comp={agg['average_final_completion']['mean']:.3f}, "
                f"forget={agg['mean_forgetting']['mean']:.4f}, "
                f"xfer={agg['mean_transfer_vs_scratch']['mean']:.4f}, "
                f"replay={agg['replay_steps']['mean']:.0f}, "
                f"sec={agg['wall_clock_sec']['mean']:.2f}",
                flush=True,
            )

    cond_map = dict(conditions)
    repeatability: dict[str, Any] = {}
    for target in (
        "snn_surrogate_onehot_replay_reservoir_balanced",
        "snn_surrogate_task_head_replay_reservoir_balanced",
    ):
        rep_a = run_continual_sequence(
            cond_map[target],
            experiment_id="EXP-0008",
            seed=seeds[0],
            episodes_per_phase=episodes_per_phase,
            eval_episodes=eval_episodes,
            tasks=tasks,
            output_dir=output_dir,
            run_id=f"{target}-repeat-a",
            repo_root=repo_root,
        )
        rep_b = run_continual_sequence(
            cond_map[target],
            experiment_id="EXP-0008",
            seed=seeds[0],
            episodes_per_phase=episodes_per_phase,
            eval_episodes=eval_episodes,
            tasks=tasks,
            output_dir=output_dir,
            run_id=f"{target}-repeat-b",
            repo_root=repo_root,
        )
        repeatability[target] = {
            "seed": seeds[0],
            "parameter_count": rep_a.parameter_count,
            "run_a_average_final_return": rep_a.average_final_return,
            "run_b_average_final_return": rep_b.average_final_return,
            "run_a_mean_forgetting": rep_a.mean_forgetting,
            "run_b_mean_forgetting": rep_b.mean_forgetting,
            "run_a_memory_bytes_stored": rep_a.memory_bytes_stored,
            "run_b_memory_bytes_stored": rep_b.memory_bytes_stored,
            "run_a_replay_steps": rep_a.replay_steps,
            "run_b_replay_steps": rep_b.replay_steps,
            "run_a_transition_digest": rep_a.transition_digest,
            "run_b_transition_digest": rep_b.transition_digest,
            "identical": (
                rep_a.transition_digest == rep_b.transition_digest
                and rep_a.return_matrix == rep_b.return_matrix
                and rep_a.mean_forgetting == rep_b.mean_forgetting
                and rep_a.memory_bytes_stored == rep_b.memory_bytes_stored
                and rep_a.replay_steps == rep_b.replay_steps
                and rep_a.parameter_count == rep_b.parameter_count
            ),
        }

    total_batch_sec = round(time.perf_counter() - t_batch_start, 3)
    criteria_eval = _evaluate_preregistered_criteria(aggregates, repeatability)

    report = {
        "experiment_id": "EXP-0008",
        "protocol_paradigm": "Task-IL (opaque discrete task_id index conditioned)",
        "seeds": seeds,
        "episodes_per_phase": episodes_per_phase,
        "eval_episodes": eval_episodes,
        "tasks": [t.task_id for t in tasks],
        "total_batch_wall_clock_sec": total_batch_sec,
        "preregistered_criteria_evaluation": criteria_eval,
        "repeatability_check": repeatability,
        "aggregates": aggregates,
        "per_condition_seeds": per_condition_seeds,
    }
    exp_dir = output_dir / "EXP-0008"
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_path = exp_dir / "comparison_summary.json"
    summary_path.write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    csv_path = exp_dir / "comparison_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "condition",
                "context_mode",
                "parameter_count_mean",
                "final_return_mean",
                "final_return_std",
                "final_completion_mean",
                "final_completion_std",
                "mean_forgetting_mean",
                "mean_forgetting_std",
                "transfer_vs_scratch_mean",
                "transfer_vs_scratch_std",
                "bytes_stored_mean",
                "replay_steps_mean",
                "env_steps_mean",
                "wall_clock_sec_mean",
            ]
        )
        for cond_name, agg in aggregates.items():
            writer.writerow(
                [
                    cond_name,
                    agg["context_mode"],
                    agg["parameter_count"]["mean"],
                    agg["average_final_return"]["mean"],
                    agg["average_final_return"]["std"],
                    agg["average_final_completion"]["mean"],
                    agg["average_final_completion"]["std"],
                    agg["mean_forgetting"]["mean"],
                    agg["mean_forgetting"]["std"],
                    agg["mean_transfer_vs_scratch"]["mean"],
                    agg["mean_transfer_vs_scratch"]["std"],
                    agg["memory_bytes_stored"]["mean"],
                    agg["replay_steps"]["mean"],
                    agg["total_env_steps"]["mean"],
                    agg["wall_clock_sec"]["mean"],
                ]
            )

    print(
        f"Wrote {summary_path} and {csv_path} in {total_batch_sec}s; criteria={criteria_eval}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
