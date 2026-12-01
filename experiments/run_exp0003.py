"""Run preregistered M3 prediction & curiosity comparison (EXP-0003) across 5 seeds."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import yaml

from neurogenesis.config import (
    EnvironmentConfig,
    ExperimentConfig,
    ExplorationConfig,
    LearnerConfig,
    PlasticityConfig,
    PredictionConfig,
    SNNConfig,
)
from neurogenesis.experiments import run_experiment


def _read_last20(csv_path: Path) -> tuple[float, float]:
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", newline="")))
    tail = rows[-20:]
    return (
        sum(float(r["total_return"]) for r in tail) / len(tail),
        sum(float(r["reached_goal"]) for r in tail) / len(tail),
    )


def _run_suite(
    conditions: list[tuple[str, LearnerConfig]],
    *,
    env_cfg: EnvironmentConfig,
    seeds: list[int],
    episodes: int,
    output_dir: Path,
    repo_root: Path,
    run_prefix: str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    per_condition: dict[str, list[dict[str, Any]]] = {}
    aggregates: dict[str, dict[str, Any]] = {}

    for cond_name, learner_cfg in conditions:
        rows: list[dict[str, Any]] = []
        for seed in seeds:
            cfg = ExperimentConfig(
                experiment_id="EXP-0003",
                seed=seed,
                split="train",
                episodes=episodes,
                output_dir=str(output_dir),
                environment=env_cfg,
                learner=learner_cfg,
            )
            t0 = time.perf_counter()
            summary = run_experiment(
                cfg, run_id=f"{run_prefix}{cond_name}-seed{seed}", repo_root=repo_root
            )
            elapsed = time.perf_counter() - t0
            last20_ret, last20_comp = _read_last20(summary.artifact_dir / "metrics_per_episode.csv")
            metrics_json = json.loads(
                (summary.artifact_dir / "metrics.json").read_text(encoding="utf-8")
            )
            diag_ns = metrics_json["noise_seeking_diagnostics"]
            row: dict[str, Any] = {
                "seed": seed,
                "mean_return": summary.mean_return,
                "completion_rate": summary.completion_rate,
                "last20_mean_return": round(last20_ret, 6),
                "last20_completion_rate": round(last20_comp, 6),
                "mean_steps": summary.mean_steps,
                "heldout_val_prediction_mse": summary.heldout_val_prediction_mse,
                "heldout_test_prediction_mse": summary.heldout_test_prediction_mse,
                "mean_intrinsic_reward": summary.mean_intrinsic_reward,
                "total_intrinsic_reward": summary.total_intrinsic_reward,
                "state_coverage": summary.state_coverage,
                "distractor_visit_rate": summary.distractor_visit_rate,
                "intrinsic_cap_violations": diag_ns["intrinsic_cap_violations"],
                "intrinsic_without_progress": diag_ns["intrinsic_without_progress"],
                "wall_clock_sec": round(elapsed, 4),
                "transition_digest": summary.transition_digest,
            }
            diag_file = summary.artifact_dir / "neural_diagnostics.json"
            if diag_file.is_file():
                neural_diag = json.loads(diag_file.read_text(encoding="utf-8"))
                row["is_stable"] = neural_diag["stability"]["is_stable"]
                row["final_weight_l2"] = neural_diag["weights"]["final"]["total_l2_norm"]
            rows.append(row)

        per_condition[cond_name] = rows
        returns = [r["mean_return"] for r in rows]
        comps = [r["completion_rate"] for r in rows]
        agg: dict[str, Any] = {
            "n_seeds": len(rows),
            "mean_return_avg": round(statistics.mean(returns), 6),
            "mean_return_std": round(statistics.stdev(returns), 6),
            "mean_return_min": round(min(returns), 6),
            "mean_return_max": round(max(returns), 6),
            "completion_rate_avg": round(statistics.mean(comps), 6),
            "completion_rate_std": round(statistics.stdev(comps), 6),
            "last20_return_avg": round(statistics.mean(r["last20_mean_return"] for r in rows), 6),
            "last20_completion_avg": round(
                statistics.mean(r["last20_completion_rate"] for r in rows), 6
            ),
            "mean_intrinsic_reward_avg": round(
                statistics.mean(r["mean_intrinsic_reward"] for r in rows), 6
            ),
            "state_coverage_avg": round(statistics.mean(r["state_coverage"] for r in rows), 6),
            "distractor_visit_rate_avg": round(
                statistics.mean(r["distractor_visit_rate"] for r in rows), 6
            ),
            "intrinsic_cap_violations_total": sum(r["intrinsic_cap_violations"] for r in rows),
            "wall_clock_sec_avg": round(statistics.mean(r["wall_clock_sec"] for r in rows), 4),
        }
        val_mses = [
            r["heldout_val_prediction_mse"]
            for r in rows
            if r["heldout_val_prediction_mse"] is not None
        ]
        test_mses = [
            r["heldout_test_prediction_mse"]
            for r in rows
            if r["heldout_test_prediction_mse"] is not None
        ]
        if val_mses and test_mses:
            agg["heldout_val_mse_avg"] = round(statistics.mean(val_mses), 6)
            agg["heldout_test_mse_avg"] = round(statistics.mean(test_mses), 6)
        if "is_stable" in rows[0]:
            agg["unstable_seeds"] = [r["seed"] for r in rows if not r["is_stable"]]
        aggregates[cond_name] = agg

    return per_condition, aggregates


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    card_path = repo_root / "experiments" / "cards" / "EXP-0003-m3-prediction-curiosity.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    seeds: list[int] = [int(s) for s in card["seeds"]]
    episodes = 100

    clean_env = EnvironmentConfig(
        width=5,
        height=5,
        max_steps=50,
        start=(0, 0),
        goal=(4, 4),
        obstacles=((1, 1), (2, 2), (3, 1)),
        step_penalty=-0.02,
        goal_reward=1.0,
        noise_dim=0,
        distractor_cell=None,
    )
    tv_env = EnvironmentConfig(
        width=5,
        height=5,
        max_steps=50,
        start=(0, 0),
        goal=(4, 4),
        obstacles=((1, 1), (2, 2), (3, 1)),
        step_penalty=-0.02,
        goal_reward=1.0,
        noise_dim=4,
        distractor_cell=(0, 1),
    )

    snn_cfg = SNNConfig(hidden_size=32, num_steps=8, tau_m_ms=20.0, dt_ms=1.0, refractory_ms=2.0)
    pred_cfg = PredictionConfig(hidden_dim=32, learning_rate=0.005, eval_episodes=10)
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
    )
    stdp_cfg = PlasticityConfig(
        rule="stdp",
        enabled=True,
        a_plus=0.01,
        a_minus=0.0105,
        tau_plus_ms=20.0,
        tau_minus_ms=20.0,
        w_min=-2.0,
        w_max=2.0,
    )

    clean_conditions: list[tuple[str, LearnerConfig]] = [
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
                plasticity=PlasticityConfig(rule="fixed", enabled=False),
            ),
        ),
        (
            "snn_stdp",
            LearnerConfig(
                kind="snn_stdp",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                plasticity=stdp_cfg,
            ),
        ),
        (
            "snn_rstdp",
            LearnerConfig(
                kind="snn_rstdp",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                plasticity=rstdp_cfg,
            ),
        ),
        (
            "snn_surrogate",
            LearnerConfig(
                kind="snn_surrogate", learning_rate=0.01, discount=0.95, epsilon=0.1, snn=snn_cfg
            ),
        ),
        (
            "snn_rstdp_random",
            LearnerConfig(
                kind="snn_rstdp",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                plasticity=rstdp_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(strategy="random"),
            ),
        ),
        (
            "snn_rstdp_pred_error",
            LearnerConfig(
                kind="snn_rstdp",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                plasticity=rstdp_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy="prediction_error", intrinsic_scale=0.5, intrinsic_max=0.08
                ),
            ),
        ),
        (
            "snn_rstdp_lp",
            LearnerConfig(
                kind="snn_rstdp",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                plasticity=rstdp_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy="learning_progress",
                    intrinsic_scale=0.5,
                    intrinsic_max=0.08,
                    lp_window_size=10,
                    lp_ema_alpha=0.2,
                ),
            ),
        ),
        (
            "snn_surrogate_random",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(strategy="random"),
            ),
        ),
        (
            "snn_surrogate_pred_error",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy="prediction_error", intrinsic_scale=0.5, intrinsic_max=0.08
                ),
            ),
        ),
        (
            "snn_surrogate_lp",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy="learning_progress",
                    intrinsic_scale=0.5,
                    intrinsic_max=0.08,
                    lp_window_size=10,
                    lp_ema_alpha=0.2,
                ),
            ),
        ),
    ]

    tv_conditions: list[tuple[str, LearnerConfig]] = [
        (
            "snn_surrogate_tv_random",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(strategy="random"),
            ),
        ),
        (
            "snn_surrogate_tv_reward_only",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(strategy="reward_only"),
            ),
        ),
        (
            "snn_surrogate_tv_pred_error",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy="prediction_error", intrinsic_scale=1.0, intrinsic_max=0.08
                ),
            ),
        ),
        (
            "snn_surrogate_tv_lp",
            LearnerConfig(
                kind="snn_surrogate",
                learning_rate=0.01,
                discount=0.95,
                epsilon=0.1,
                snn=snn_cfg,
                prediction=pred_cfg,
                exploration=ExplorationConfig(
                    strategy="learning_progress",
                    intrinsic_scale=1.0,
                    intrinsic_max=0.08,
                    lp_window_size=10,
                    lp_ema_alpha=0.2,
                ),
            ),
        ),
    ]

    output_dir = repo_root / "artifacts"
    clean_seeds, clean_aggs = _run_suite(
        clean_conditions,
        env_cfg=clean_env,
        seeds=seeds,
        episodes=episodes,
        output_dir=output_dir,
        repo_root=repo_root,
        run_prefix="clean-",
    )
    tv_seeds, tv_aggs = _run_suite(
        tv_conditions,
        env_cfg=tv_env,
        seeds=seeds,
        episodes=episodes,
        output_dir=output_dir,
        repo_root=repo_root,
        run_prefix="",
    )

    clean_map = dict(clean_conditions)
    repeatability: dict[str, Any] = {}
    for target in ("snn_surrogate_pred_error", "snn_surrogate_lp"):
        repeat_cfg = ExperimentConfig(
            experiment_id="EXP-0003",
            seed=seeds[0],
            split="train",
            episodes=episodes,
            output_dir=str(output_dir),
            environment=clean_env,
            learner=clean_map[target],
        )
        rep_a = run_experiment(repeat_cfg, run_id=f"{target}-repeat-a", repo_root=repo_root)
        rep_b = run_experiment(repeat_cfg, run_id=f"{target}-repeat-b", repo_root=repo_root)
        repeatability[target] = {
            "seed": seeds[0],
            "run_a_mean_return": rep_a.mean_return,
            "run_b_mean_return": rep_b.mean_return,
            "run_a_completion_rate": rep_a.completion_rate,
            "run_b_completion_rate": rep_b.completion_rate,
            "run_a_heldout_test_mse": rep_a.heldout_test_prediction_mse,
            "run_b_heldout_test_mse": rep_b.heldout_test_prediction_mse,
            "run_a_total_intrinsic": rep_a.total_intrinsic_reward,
            "run_b_total_intrinsic": rep_b.total_intrinsic_reward,
            "run_a_transition_digest": rep_a.transition_digest,
            "run_b_transition_digest": rep_b.transition_digest,
            "run_a_spike_digest": rep_a.spike_train_digest,
            "run_b_spike_digest": rep_b.spike_train_digest,
            "identical": (
                rep_a.transition_digest == rep_b.transition_digest
                and rep_a.spike_train_digest == rep_b.spike_train_digest
                and rep_a.mean_return == rep_b.mean_return
                and rep_a.heldout_test_prediction_mse == rep_b.heldout_test_prediction_mse
                and rep_a.total_intrinsic_reward == rep_b.total_intrinsic_reward
            ),
        }

    report = {
        "experiment_id": "EXP-0003",
        "seeds": seeds,
        "episodes_per_seed": episodes,
        "repeatability_check": repeatability,
        "clean_aggregates": clean_aggs,
        "noisy_tv_aggregates": tv_aggs,
        "clean_per_condition_seeds": clean_seeds,
        "noisy_tv_per_condition_seeds": tv_seeds,
    }
    summary_path = output_dir / "EXP-0003" / "comparison_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
