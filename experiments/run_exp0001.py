"""Run preregistered M1 baseline comparison (EXP-0001) across 5 paired seeds."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import yaml

from neurogenesis.config import EnvironmentConfig, ExperimentConfig, LearnerConfig, SNNConfig
from neurogenesis.experiments import run_experiment


def _read_last20(csv_path: Path) -> tuple[float, float]:
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", newline="")))
    tail = rows[-20:]
    last20_ret = sum(float(r["total_return"]) for r in tail) / len(tail)
    last20_comp = sum(float(r["reached_goal"]) for r in tail) / len(tail)
    return last20_ret, last20_comp


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    card = yaml.safe_load(
        (repo_root / "experiments" / "cards" / "EXP-0001-m1-snn-baseline.yaml").read_text(
            encoding="utf-8"
        )
    )
    seeds: list[int] = [int(s) for s in card["seeds"]]
    episodes = 100
    env_cfg = EnvironmentConfig(
        width=5,
        height=5,
        max_steps=50,
        start=(0, 0),
        goal=(4, 4),
        obstacles=((1, 1), (2, 2), (3, 1)),
        step_penalty=-0.02,
        goal_reward=1.0,
    )
    snn_cfg = SNNConfig(hidden_size=32, num_steps=8, tau_m_ms=20.0, dt_ms=1.0)
    learners: list[tuple[str, LearnerConfig]] = [
        ("random", LearnerConfig(kind="random", learning_rate=0.1, discount=0.95, epsilon=0.1)),
        (
            "tabular_q",
            LearnerConfig(kind="tabular_q", learning_rate=0.25, discount=0.95, epsilon=0.1),
        ),
        (
            "linear_rate",
            LearnerConfig(kind="linear_rate", learning_rate=0.1, discount=0.95, epsilon=0.1),
        ),
        (
            "snn_fixed",
            LearnerConfig(
                kind="snn_fixed",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
            ),
        ),
        (
            "snn_surrogate",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
            ),
        ),
    ]

    output_dir = repo_root / "artifacts"
    per_condition: dict[str, list[dict[str, Any]]] = {}

    for kind, learner_cfg in learners:
        rows: list[dict[str, Any]] = []
        for seed in seeds:
            cfg = ExperimentConfig(
                experiment_id="EXP-0001",
                seed=seed,
                split="train",
                episodes=episodes,
                output_dir=str(output_dir),
                environment=env_cfg,
                learner=learner_cfg,
            )
            t0 = time.perf_counter()
            summary = run_experiment(cfg, run_id=f"{kind}-seed{seed}", repo_root=repo_root)
            elapsed = time.perf_counter() - t0
            last20_ret, last20_comp = _read_last20(summary.artifact_dir / "metrics_per_episode.csv")

            row: dict[str, Any] = {
                "seed": seed,
                "mean_return": summary.mean_return,
                "completion_rate": summary.completion_rate,
                "mean_steps": summary.mean_steps,
                "last20_mean_return": round(last20_ret, 6),
                "last20_completion_rate": round(last20_comp, 6),
                "wall_clock_sec": round(elapsed, 4),
                "transition_digest": summary.transition_digest,
                "spike_train_digest": summary.spike_train_digest,
            }
            diag_file = summary.artifact_dir / "neural_diagnostics.json"
            if diag_file.is_file():
                diag = json.loads(diag_file.read_text(encoding="utf-8"))
                row["mean_firing_rate_hz"] = diag["activity_summary"]["mean_firing_rate_hz"]
                row["spike_sparsity"] = diag["activity_summary"]["spike_sparsity"]
                row["silent_unit_fraction"] = diag["activity_summary"]["silent_unit_fraction"]
                row["exploding_activity"] = diag["stability"]["exploding_activity"]
                row["final_weight_l2"] = diag["weights"]["final"]["total_l2_norm"]
            rows.append(row)
        per_condition[kind] = rows

    # Same-seed repeatability check (two consecutive SNN runs)
    repeat_cfg = ExperimentConfig(
        experiment_id="EXP-0001",
        seed=seeds[0],
        split="train",
        episodes=episodes,
        output_dir=str(output_dir),
        environment=env_cfg,
        learner=learners[-1][1],
    )
    rep_a = run_experiment(repeat_cfg, run_id="repeat-check-a", repo_root=repo_root)
    rep_b = run_experiment(repeat_cfg, run_id="repeat-check-b", repo_root=repo_root)

    aggregates: dict[str, dict[str, Any]] = {}
    for kind, rows in per_condition.items():
        returns = [r["mean_return"] for r in rows]
        comps = [r["completion_rate"] for r in rows]
        last20_r = [r["last20_mean_return"] for r in rows]
        last20_c = [r["last20_completion_rate"] for r in rows]
        agg: dict[str, Any] = {
            "n_seeds": len(rows),
            "mean_return_avg": round(statistics.mean(returns), 6),
            "mean_return_std": round(statistics.stdev(returns), 6),
            "mean_return_min": round(min(returns), 6),
            "mean_return_max": round(max(returns), 6),
            "completion_rate_avg": round(statistics.mean(comps), 6),
            "completion_rate_std": round(statistics.stdev(comps), 6),
            "last20_return_avg": round(statistics.mean(last20_r), 6),
            "last20_completion_avg": round(statistics.mean(last20_c), 6),
            "wall_clock_sec_avg": round(statistics.mean(r["wall_clock_sec"] for r in rows), 4),
            "non_converged_seeds": [r["seed"] for r in rows if r["last20_completion_rate"] < 0.5],
        }
        if "spike_sparsity" in rows[0]:
            agg["firing_rate_hz_avg"] = round(
                statistics.mean(r["mean_firing_rate_hz"] for r in rows), 4
            )
            agg["spike_sparsity_avg"] = round(statistics.mean(r["spike_sparsity"] for r in rows), 6)
            agg["silent_unit_frac_avg"] = round(
                statistics.mean(r["silent_unit_fraction"] for r in rows), 6
            )
        aggregates[kind] = agg

    report = {
        "experiment_id": "EXP-0001",
        "seeds": seeds,
        "episodes_per_seed": episodes,
        "repeatability_check": {
            "seed": seeds[0],
            "run_a_spike_digest": rep_a.spike_train_digest,
            "run_b_spike_digest": rep_b.spike_train_digest,
            "identical_spike_train": (
                rep_a.spike_train_digest is not None
                and rep_a.spike_train_digest == rep_b.spike_train_digest
            ),
            "identical_transitions": rep_a.transition_digest == rep_b.transition_digest,
            "identical_mean_return": rep_a.mean_return == rep_b.mean_return,
        },
        "aggregates": aggregates,
        "per_condition_seeds": per_condition,
    }
    summary_path = output_dir / "EXP-0001" / "comparison_summary.json"
    summary_path.write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
