"""Run preregistered M5 meta-plasticity & transfer experiment (EXP-0005) across 5 seeds."""

from __future__ import annotations

import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch
import yaml

from neurogenesis.config import (
    LearnerConfig,
    MemoryConfig,
    MetaBound,
    MetaControllerConfig,
    PlasticityConfig,
    SNNConfig,
)
from neurogenesis.curriculum import (
    ProceduralTaskGenerator,
    compute_task_diversity,
    generate_heldout_eval_tasks,
    verify_no_task_leakage,
)
from neurogenesis.experiments import TaskSpec, default_continual_tasks, run_continual_sequence


def _stat_block(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(values), 6),
        "std": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def _build_suites() -> tuple[dict[str, tuple[TaskSpec, ...]], dict[str, Any]]:
    fixed_m4 = default_continual_tasks()
    train_4x4_gen = ProceduralTaskGenerator(
        base_seed=5000,
        split="train",
        width=4,
        height=4,
        max_steps=40,
        min_obstacles=1,
        max_obstacles=3,
        min_manhattan=3,
    ).generate_batch(3)
    heldout_5x5_gen = generate_heldout_eval_tasks(
        3,
        base_seed=9000,
        split="test",
        width=5,
        height=5,
        max_steps=50,
        min_obstacles=2,
        max_obstacles=4,
        min_manhattan=4,
    )
    verify_no_task_leakage(train_4x4_gen, heldout_5x5_gen)
    verify_no_task_leakage(train_4x4_gen, fixed_m4)

    train_4x4_specs = tuple(g.task_spec for g in train_4x4_gen)
    heldout_5x5_specs = tuple(g.task_spec for g in heldout_5x5_gen)
    suites = {
        "fixed_m4": fixed_m4,
        "heldout_generated": heldout_5x5_specs,
        "cross_env_4x4_to_5x5": (*train_4x4_specs, *heldout_5x5_specs),
    }
    diversity = {
        "train_4x4_curriculum": compute_task_diversity(train_4x4_gen),
        "heldout_5x5_test": compute_task_diversity(heldout_5x5_gen),
        "fixed_m4": compute_task_diversity(fixed_m4),
    }
    return suites, diversity


def _build_learner_variants() -> dict[str, LearnerConfig]:
    snn_cfg = SNNConfig(hidden_size=32, num_steps=8, tau_m_ms=20.0, dt_ms=1.0, refractory_ms=2.0)
    rstdp_cfg = PlasticityConfig(
        rule="rstdp",
        enabled=True,
        a_plus=0.01,
        a_minus=0.0105,
        tau_plus_ms=20.0,
        tau_minus_ms=20.0,
        tau_e_ms=100.0,
        eligibility_lr=0.05,
        modulator_clip=1.0,
        modulator_mode="rpe",
        w_min=-2.0,
        w_max=2.0,
        row_l2_max=4.0,
    )
    mem_cfg = MemoryConfig(
        capacity=450,
        eviction_policy="reservoir",
        replay_policy="task_balanced",
        replay_steps=1,
    )
    return {
        "random_reference": LearnerConfig(kind="random"),
        "linear_rate_frozen": LearnerConfig(
            kind="linear_rate",
            learning_rate=0.1,
            discount=0.95,
            epsilon=0.1,
            memory=mem_cfg,
        ),
        "linear_rate_meta": LearnerConfig(
            kind="linear_rate",
            learning_rate=0.1,
            discount=0.95,
            epsilon=0.1,
            memory=mem_cfg,
            meta=MetaControllerConfig(
                enabled=True,
                update_interval_episodes=5,
                regression_tolerance=0.02,
                bounds=(
                    MetaBound("learning_rate", 0.05, 0.25, 0.025),
                    MetaBound("replay_steps", 0, 2, 1),
                ),
            ),
        ),
        "snn_surrogate_frozen": LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            discount=0.95,
            epsilon=0.1,
            snn=snn_cfg,
            memory=mem_cfg,
        ),
        "snn_surrogate_meta": LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            discount=0.95,
            epsilon=0.1,
            snn=snn_cfg,
            memory=mem_cfg,
            meta=MetaControllerConfig(
                enabled=True,
                update_interval_episodes=5,
                regression_tolerance=0.02,
                bounds=(
                    MetaBound("learning_rate", 0.005, 0.03, 0.005),
                    MetaBound("replay_steps", 0, 2, 1),
                ),
            ),
        ),
        "snn_rstdp_frozen": LearnerConfig(
            kind="snn_rstdp",
            learning_rate=0.01,
            discount=0.95,
            epsilon=0.1,
            snn=snn_cfg,
            plasticity=rstdp_cfg,
            memory=mem_cfg,
        ),
        "snn_rstdp_meta": LearnerConfig(
            kind="snn_rstdp",
            learning_rate=0.01,
            discount=0.95,
            epsilon=0.1,
            snn=snn_cfg,
            plasticity=rstdp_cfg,
            memory=mem_cfg,
            meta=MetaControllerConfig(
                enabled=True,
                update_interval_episodes=5,
                regression_tolerance=0.02,
                bounds=(
                    MetaBound("eligibility_lr", 0.02, 0.15, 0.025),
                    MetaBound("tau_e_ms", 50.0, 250.0, 25.0),
                    MetaBound("replay_steps", 0, 2, 1),
                ),
            ),
        ),
    }


def _run_one_seed(
    args: tuple[str, str, LearnerConfig, tuple[TaskSpec, ...], int, int, int, str, str],
) -> dict[str, Any]:
    (
        suite_name,
        cond_name,
        learner_cfg,
        tasks,
        seed,
        episodes_per_phase,
        eval_episodes,
        out_str,
        root_str,
    ) = args
    torch.set_num_threads(1)
    summary = run_continual_sequence(
        learner_cfg,
        experiment_id="EXP-0005",
        seed=seed,
        episodes_per_phase=episodes_per_phase,
        eval_episodes=eval_episodes,
        tasks=tasks,
        output_dir=out_str,
        run_id=f"{suite_name}-{cond_name}-seed{seed}",
        repo_root=Path(root_str),
    )
    k = len(tasks)
    zero_shot_all = sum(
        summary.return_matrix[j][j] - summary.return_matrix[0][j] for j in range(1, k)
    ) / max(1, k - 1)
    if suite_name == "cross_env_4x4_to_5x5":
        heldout_final_ret = sum(summary.return_matrix[-1][3:]) / 3.0
        heldout_final_comp = sum(summary.completion_matrix[-1][3:]) / 3.0
        heldout_zero_shot = (
            sum(summary.return_matrix[3][j] - summary.return_matrix[0][j] for j in range(3, 6))
            / 3.0
        )
        heldout_xfer_scratch = (
            sum(summary.return_matrix[j + 1][j] - summary.scratch_returns[j] for j in range(3, 6))
            / 3.0
        )
        heldout_forget = (
            sum(
                max(summary.return_matrix[p][j] for p in range(j + 1, 6))
                - summary.return_matrix[-1][j]
                for j in range(3, 5)
            )
            / 2.0
        )
    else:
        heldout_final_ret = summary.average_final_return
        heldout_final_comp = summary.average_final_completion
        heldout_zero_shot = zero_shot_all
        heldout_xfer_scratch = summary.mean_transfer_vs_scratch
        heldout_forget = summary.mean_forgetting

    rollbacks = sum(1 for entry in summary.meta_change_log if entry.get("action") == "rollback")
    return {
        "seed": seed,
        "average_final_return": round(heldout_final_ret, 6),
        "average_final_completion": round(heldout_final_comp, 6),
        "mean_forgetting": round(heldout_forget, 6),
        "mean_transfer_vs_scratch": round(heldout_xfer_scratch, 6),
        "mean_zero_shot_transfer": round(heldout_zero_shot, 6),
        "meta_change_count": summary.meta_change_count,
        "meta_rollback_count": rollbacks,
        "meta_change_log": list(summary.meta_change_log),
        "replay_steps": summary.replay_steps,
        "total_env_steps": summary.total_env_steps,
        "wall_clock_sec": summary.wall_clock_sec,
        "transition_digest": summary.transition_digest,
    }


def main() -> int:
    torch.set_num_threads(1)
    repo_root = Path(__file__).resolve().parents[1]
    card_path = repo_root / "experiments" / "cards" / "EXP-0005-m5-meta-transfer.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))

    seeds: list[int] = [int(s) for s in card["seeds"]]
    episodes_per_phase = int(card["controlled_variables"][0]["episodes_per_phase"])
    eval_episodes = int(card["controlled_variables"][1]["eval_episodes_per_task"])

    suites, diversity = _build_suites()
    variants = _build_learner_variants()

    schedule: list[tuple[str, str]] = [
        ("fixed_m4", "random_reference"),
        ("heldout_generated", "random_reference"),
    ]
    for suite_name in ("fixed_m4", "heldout_generated", "cross_env_4x4_to_5x5"):
        for cond_name in (
            "linear_rate_frozen",
            "linear_rate_meta",
            "snn_surrogate_frozen",
            "snn_surrogate_meta",
            "snn_rstdp_frozen",
            "snn_rstdp_meta",
        ):
            schedule.append((suite_name, cond_name))

    output_dir = repo_root / "artifacts"
    per_run_seeds: dict[str, list[dict[str, Any]]] = {}
    aggregates: dict[str, dict[str, Any]] = {}

    with ProcessPoolExecutor(max_workers=len(seeds)) as pool:
        for suite_name, cond_name in schedule:
            key = f"{suite_name}/{cond_name}"
            tasks = suites[suite_name]
            cfg = variants[cond_name]
            job_args = [
                (
                    suite_name,
                    cond_name,
                    cfg,
                    tasks,
                    seed,
                    episodes_per_phase,
                    eval_episodes,
                    str(output_dir),
                    str(repo_root),
                )
                for seed in seeds
            ]
            rows = list(pool.map(_run_one_seed, job_args))
            per_run_seeds[key] = rows
            aggregates[key] = {
                "average_final_return": _stat_block([r["average_final_return"] for r in rows]),
                "average_final_completion": _stat_block(
                    [r["average_final_completion"] for r in rows]
                ),
                "mean_forgetting": _stat_block([r["mean_forgetting"] for r in rows]),
                "mean_transfer_vs_scratch": _stat_block(
                    [r["mean_transfer_vs_scratch"] for r in rows]
                ),
                "mean_zero_shot_transfer": _stat_block(
                    [r["mean_zero_shot_transfer"] for r in rows]
                ),
                "meta_change_count": _stat_block([float(r["meta_change_count"]) for r in rows]),
                "meta_rollback_count": _stat_block([float(r["meta_rollback_count"]) for r in rows]),
                "replay_steps": _stat_block([float(r["replay_steps"]) for r in rows]),
                "total_env_steps": _stat_block([float(r["total_env_steps"]) for r in rows]),
                "wall_clock_sec": _stat_block([float(r["wall_clock_sec"]) for r in rows]),
            }
            agg = aggregates[key]
            print(
                f"[EXP-0005] {key}: ret={agg['average_final_return']['mean']:.4f}, "
                f"comp={agg['average_final_completion']['mean']:.3f}, "
                f"forget={agg['mean_forgetting']['mean']:.4f}, "
                f"xfer={agg['mean_transfer_vs_scratch']['mean']:.4f}, "
                f"zs={agg['mean_zero_shot_transfer']['mean']:.4f}, "
                f"meta_chg={agg['meta_change_count']['mean']:.1f}, "
                f"rb={agg['meta_rollback_count']['mean']:.1f}, "
                f"sec={agg['wall_clock_sec']['mean']:.2f}",
                flush=True,
            )

    repeatability: dict[str, Any] = {}
    for suite_name, cond_name in (
        ("fixed_m4", "linear_rate_meta"),
        ("heldout_generated", "snn_surrogate_meta"),
    ):
        key = f"{suite_name}/{cond_name}"
        rep_a = run_continual_sequence(
            variants[cond_name],
            experiment_id="EXP-0005",
            seed=seeds[0],
            episodes_per_phase=episodes_per_phase,
            eval_episodes=eval_episodes,
            tasks=suites[suite_name],
            output_dir=output_dir,
            run_id=f"{suite_name}-{cond_name}-repeat-a",
            repo_root=repo_root,
        )
        rep_b = run_continual_sequence(
            variants[cond_name],
            experiment_id="EXP-0005",
            seed=seeds[0],
            episodes_per_phase=episodes_per_phase,
            eval_episodes=eval_episodes,
            tasks=suites[suite_name],
            output_dir=output_dir,
            run_id=f"{suite_name}-{cond_name}-repeat-b",
            repo_root=repo_root,
        )
        repeatability[key] = {
            "seed": seeds[0],
            "run_a_average_final_return": rep_a.average_final_return,
            "run_b_average_final_return": rep_b.average_final_return,
            "run_a_mean_forgetting": rep_a.mean_forgetting,
            "run_b_mean_forgetting": rep_b.mean_forgetting,
            "run_a_meta_change_count": rep_a.meta_change_count,
            "run_b_meta_change_count": rep_b.meta_change_count,
            "run_a_meta_change_log": list(rep_a.meta_change_log),
            "run_b_meta_change_log": list(rep_b.meta_change_log),
            "run_a_transition_digest": rep_a.transition_digest,
            "run_b_transition_digest": rep_b.transition_digest,
            "identical": (
                rep_a.transition_digest == rep_b.transition_digest
                and rep_a.return_matrix == rep_b.return_matrix
                and rep_a.mean_forgetting == rep_b.mean_forgetting
                and rep_a.meta_change_log == rep_b.meta_change_log
            ),
        }

    report = {
        "experiment_id": "EXP-0005",
        "seeds": seeds,
        "episodes_per_phase": episodes_per_phase,
        "eval_episodes": eval_episodes,
        "task_diversity": diversity,
        "repeatability_check": repeatability,
        "aggregates": aggregates,
        "per_run_seeds": per_run_seeds,
    }
    summary_path = output_dir / "EXP-0005" / "comparison_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
