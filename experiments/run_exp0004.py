"""Run preregistered M4 memory & replay ablation (EXP-0004) across 5 seeds."""

from __future__ import annotations

import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch
import yaml

from neurogenesis.config import (
    ExplorationConfig,
    LearnerConfig,
    MemoryConfig,
    PlasticityConfig,
    PredictionConfig,
    SNNConfig,
)
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence


def _stat_block(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(values), 6),
        "std": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def _memory_variants(
    prefix: str,
    base_kwargs: dict[str, Any],
    *,
    include_fifo: bool = True,
) -> list[tuple[str, LearnerConfig]]:
    variants: list[tuple[str, MemoryConfig | None]] = [
        ("no_memory", None),
        (
            "memory_no_replay",
            MemoryConfig(
                capacity=450,
                eviction_policy="fifo",
                replay_policy="uniform",
                replay_steps=0,
            ),
        ),
    ]
    if include_fifo:
        variants.append(
            (
                "replay_fifo_uniform",
                MemoryConfig(
                    capacity=450,
                    eviction_policy="fifo",
                    replay_policy="uniform",
                    replay_steps=1,
                ),
            )
        )
    variants.append(
        (
            "replay_reservoir_balanced",
            MemoryConfig(
                capacity=450,
                eviction_policy="reservoir",
                replay_policy="task_balanced",
                replay_steps=1,
            ),
        )
    )
    return [
        (f"{prefix}_{suffix}", LearnerConfig(**base_kwargs, memory=mem_cfg))
        for suffix, mem_cfg in variants
    ]


def _run_one_seed(args: tuple[str, LearnerConfig, int, int, int, str, str]) -> dict[str, Any]:
    cond_name, learner_cfg, seed, episodes_per_phase, eval_episodes, out_str, root_str = args
    torch.set_num_threads(1)
    tasks = default_continual_tasks()
    summary = run_continual_sequence(
        learner_cfg,
        experiment_id="EXP-0004",
        seed=seed,
        episodes_per_phase=episodes_per_phase,
        eval_episodes=eval_episodes,
        tasks=tasks,
        output_dir=out_str,
        run_id=f"{cond_name}-seed{seed}",
        repo_root=Path(root_str),
    )
    return {
        "seed": seed,
        "average_final_return": summary.average_final_return,
        "average_final_completion": summary.average_final_completion,
        "mean_forgetting": summary.mean_forgetting,
        "mean_transfer_vs_scratch": summary.mean_transfer_vs_scratch,
        "memory_count": summary.memory_count,
        "memory_bytes_stored": summary.memory_bytes_stored,
        "replay_steps": summary.replay_steps,
        "total_env_steps": summary.total_env_steps,
        "wall_clock_sec": summary.wall_clock_sec,
        "return_matrix": [list(r) for r in summary.return_matrix],
        "scratch_returns": list(summary.scratch_returns),
        "transition_digest": summary.transition_digest,
    }


def main() -> int:
    torch.set_num_threads(1)
    repo_root = Path(__file__).resolve().parents[1]
    card_path = repo_root / "experiments" / "cards" / "EXP-0004-m4-replay-ablation.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))

    seeds: list[int] = [int(s) for s in card["seeds"]]
    episodes_per_phase = int(card["controlled_variables"][1]["episodes_per_phase"])
    eval_episodes = int(card["controlled_variables"][2]["eval_episodes_per_task"])
    tasks = default_continual_tasks()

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
    lp_pred_cfg = PredictionConfig(hidden_dim=32, learning_rate=0.005, eval_episodes=eval_episodes)
    lp_exp_cfg = ExplorationConfig(
        strategy="learning_progress",
        intrinsic_scale=0.5,
        intrinsic_max=0.08,
        lp_window_size=10,
        lp_ema_alpha=0.2,
    )

    conditions: list[tuple[str, LearnerConfig]] = [
        ("random_no_memory", LearnerConfig(kind="random")),
        ("snn_fixed_no_memory", LearnerConfig(kind="snn_fixed", snn=snn_cfg)),
        *_memory_variants(
            "tabular_q",
            {"kind": "tabular_q", "learning_rate": 0.25, "discount": 0.95, "epsilon": 0.1},
            include_fifo=True,
        ),
        *_memory_variants(
            "linear_rate",
            {"kind": "linear_rate", "learning_rate": 0.1, "discount": 0.95, "epsilon": 0.1},
            include_fifo=True,
        ),
        *_memory_variants(
            "snn_rstdp",
            {
                "kind": "snn_rstdp",
                "learning_rate": 0.01,
                "discount": 0.95,
                "epsilon": 0.1,
                "snn": snn_cfg,
                "plasticity": rstdp_cfg,
            },
            include_fifo=False,
        ),
        *_memory_variants(
            "snn_surrogate",
            {
                "kind": "snn_surrogate",
                "learning_rate": 0.01,
                "discount": 0.95,
                "epsilon": 0.1,
                "snn": snn_cfg,
            },
            include_fifo=True,
        ),
        *_memory_variants(
            "snn_surrogate_lp",
            {
                "kind": "snn_surrogate",
                "learning_rate": 0.01,
                "discount": 0.95,
                "epsilon": 0.1,
                "snn": snn_cfg,
                "prediction": lp_pred_cfg,
                "exploration": lp_exp_cfg,
            },
            include_fifo=False,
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
                "average_final_return": _stat_block([r["average_final_return"] for r in seed_rows]),
                "average_final_completion": _stat_block(
                    [r["average_final_completion"] for r in seed_rows]
                ),
                "mean_forgetting": _stat_block([r["mean_forgetting"] for r in seed_rows]),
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
                f"[EXP-0004] {cond_name}: ret={agg['average_final_return']['mean']:.4f}, "
                f"comp={agg['average_final_completion']['mean']:.3f}, "
                f"forget={agg['mean_forgetting']['mean']:.4f}, "
                f"xfer={agg['mean_transfer_vs_scratch']['mean']:.4f}, "
                f"bytes={agg['memory_bytes_stored']['mean']:.0f}, "
                f"replay={agg['replay_steps']['mean']:.0f}, "
                f"sec={agg['wall_clock_sec']['mean']:.2f}",
                flush=True,
            )

    cond_map = dict(conditions)
    repeatability: dict[str, Any] = {}
    for target in (
        "snn_surrogate_replay_fifo_uniform",
        "snn_surrogate_replay_reservoir_balanced",
    ):
        rep_a = run_continual_sequence(
            cond_map[target],
            experiment_id="EXP-0004",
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
            experiment_id="EXP-0004",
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
            ),
        }

    report = {
        "experiment_id": "EXP-0004",
        "seeds": seeds,
        "episodes_per_phase": episodes_per_phase,
        "eval_episodes": eval_episodes,
        "tasks": [t.task_id for t in tasks],
        "repeatability_check": repeatability,
        "aggregates": aggregates,
        "per_condition_seeds": per_condition_seeds,
    }
    summary_path = output_dir / "EXP-0004" / "comparison_summary.json"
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
