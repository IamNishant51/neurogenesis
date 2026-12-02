"""Run preregistered Phase 2 Task-IL SNN trunk stabilization experiment (EXP-0012)."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch
import yaml

from neurogenesis.config import LearnerConfig, MemoryConfig, SNNConfig, TaskContextConfig
from neurogenesis.experiments import default_continual_tasks, run_continual_sequence

GROUP_CHOICES: tuple[str, ...] = (
    "fast",
    "snn_task_head_ctrl",
    "snn_task_head_trunk_slow",
    "snn_auxiliary_ablation",
    "repeatability",
    "all",
)
ORDERED_GROUPS: tuple[str, ...] = (
    "fast",
    "snn_task_head_ctrl",
    "snn_task_head_trunk_slow",
    "snn_auxiliary_ablation",
)
REPEATABILITY_TARGETS: tuple[str, ...] = (
    "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk0_1",
    "snn_surrogate_onehot_replay_per_task_fifo_live_td_interval10_trunk0_1",
)
PRIMARY_CONDITION = "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk0_1"
CTRL_BEST_CONDITION = "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk1_0"


def _stat_block(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(values), 6),
        "std": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def _build_condition_groups(
    card: dict[str, Any],
) -> tuple[dict[str, list[tuple[str, LearnerConfig]]], dict[str, Any]]:
    ctrl: dict[str, Any] = {}
    for item in card["controlled_variables"]:
        ctrl.update(item)

    lrs = ctrl["learning_rates"]
    snn_raw = ctrl["snn_topology"]
    if isinstance(snn_raw, str):
        snn_cfg = SNNConfig(
            hidden_size=32, num_steps=8, tau_m_ms=20.0, dt_ms=1.0, refractory_ms=2.0
        )
    else:
        snn_cfg = SNNConfig(
            hidden_size=int(snn_raw["hidden_size"]),
            num_steps=int(snn_raw["num_steps"]),
            tau_m_ms=float(snn_raw["tau_m_ms"]),
            dt_ms=float(snn_raw["dt_ms"]),
            refractory_ms=float(snn_raw["refractory_ms"]),
        )

    capacity = int(ctrl["memory_capacity"])
    replay_policy = str(ctrl["replay_policy"])
    replay_steps = int(ctrl["replay_steps_when_enabled"])
    target_sync_steps = int(ctrl["target_sync_steps"])
    discount = float(ctrl["discount"])
    epsilon = float(ctrl["epsilon"])
    slow_scale = float(ctrl["trunk_lr_scale_values"][1])

    mem_configs: dict[tuple[str, int], MemoryConfig] = {
        (eviction, interval): MemoryConfig(
            capacity=capacity,
            eviction_policy=eviction,  # type: ignore[arg-type]
            replay_policy=replay_policy,  # type: ignore[arg-type]
            replay_steps=replay_steps,
            replay_interval=interval,
        )
        for eviction in ("reservoir", "per_task_fifo")
        for interval in (1, 10)
    }

    ctx_onehot = TaskContextConfig(mode="onehot_input", num_tasks=3)
    ctx_task_head = TaskContextConfig(mode="task_head", num_tasks=3)

    lin_kwargs: dict[str, Any] = {
        "kind": "linear_rate",
        "learning_rate": float(lrs["linear_rate"]),
        "discount": discount,
        "epsilon": epsilon,
        "context": ctx_task_head,
        "target_sync_steps": target_sync_steps,
    }
    snn_base: dict[str, Any] = {
        "kind": "snn_surrogate",
        "learning_rate": float(lrs["snn_surrogate"]),
        "discount": discount,
        "epsilon": epsilon,
        "snn": snn_cfg,
        "target_sync_steps": target_sync_steps,
    }

    def _snn_triad(trunk_scale: float) -> list[tuple[str, LearnerConfig]]:
        tag = "trunk1_0" if trunk_scale == 1.0 else "trunk0_1"
        return [
            (
                f"snn_surrogate_task_head_no_memory_live_td_{tag}",
                LearnerConfig(
                    **snn_base,
                    context=ctx_task_head,
                    memory=None,
                    trunk_lr_scale=trunk_scale,
                ),
            ),
            (
                f"snn_surrogate_task_head_replay_per_task_fifo_live_td_interval1_{tag}",
                LearnerConfig(
                    **snn_base,
                    context=ctx_task_head,
                    memory=mem_configs[("per_task_fifo", 1)],
                    trunk_lr_scale=trunk_scale,
                ),
            ),
            (
                f"snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_{tag}",
                LearnerConfig(
                    **snn_base,
                    context=ctx_task_head,
                    memory=mem_configs[("per_task_fifo", 10)],
                    trunk_lr_scale=trunk_scale,
                ),
            ),
        ]

    groups: dict[str, list[tuple[str, LearnerConfig]]] = {
        "fast": [
            ("random_no_memory", LearnerConfig(kind="random")),
            (
                "tabular_q_onehot_replay_reservoir_balanced",
                LearnerConfig(
                    kind="tabular_q",
                    learning_rate=float(lrs["tabular_q"]),
                    discount=discount,
                    epsilon=epsilon,
                    context=ctx_onehot,
                    memory=mem_configs[("reservoir", 1)],
                ),
            ),
            (
                "linear_rate_task_head_no_memory_live_td",
                LearnerConfig(**lin_kwargs, memory=None),
            ),
            (
                "linear_rate_task_head_replay_per_task_fifo_live_td_interval1",
                LearnerConfig(**lin_kwargs, memory=mem_configs[("per_task_fifo", 1)]),
            ),
            (
                "linear_rate_task_head_replay_per_task_fifo_live_td_interval10",
                LearnerConfig(**lin_kwargs, memory=mem_configs[("per_task_fifo", 10)]),
            ),
        ],
        "snn_task_head_ctrl": _snn_triad(1.0),
        "snn_task_head_trunk_slow": _snn_triad(slow_scale),
        "snn_auxiliary_ablation": [
            (
                "snn_surrogate_task_head_replay_reservoir_live_td_interval10_trunk0_1",
                LearnerConfig(
                    **snn_base,
                    context=ctx_task_head,
                    memory=mem_configs[("reservoir", 10)],
                    trunk_lr_scale=slow_scale,
                ),
            ),
            (
                "snn_surrogate_onehot_replay_per_task_fifo_live_td_interval10_trunk0_1",
                LearnerConfig(
                    **snn_base,
                    context=ctx_onehot,
                    memory=mem_configs[("per_task_fifo", 10)],
                    trunk_lr_scale=slow_scale,
                ),
            ),
        ],
    }
    return groups, ctrl


def _run_one_seed(args: tuple[str, LearnerConfig, int, int, int, str, str]) -> dict[str, Any]:
    cond_name, learner_cfg, seed, episodes_per_phase, eval_episodes, out_str, root_str = args
    torch.set_num_threads(1)
    tasks = default_continual_tasks()
    summary = run_continual_sequence(
        learner_cfg,
        experiment_id="EXP-0012",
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
    mem_stats = metrics_json["memory_stats"]
    replay_interval = learner_cfg.memory.replay_interval if learner_cfg.memory is not None else 1
    fc_in_lr = (
        round(learner_cfg.learning_rate * learner_cfg.trunk_lr_scale, 8)
        if learner_cfg.kind == "snn_surrogate"
        else None
    )
    return {
        "seed": seed,
        "parameter_count": summary.parameter_count,
        "target_shadow_parameter_count": int(metrics_json.get("target_shadow_parameter_count", 0)),
        "target_sync_steps": learner_cfg.target_sync_steps,
        "trunk_lr_scale": learner_cfg.trunk_lr_scale,
        "fc_in_learning_rate": fc_in_lr,
        "replay_interval": replay_interval,
        "context_mode": str(metrics_json.get("context_mode", "none")),
        "eviction_policy": mem_stats.get("eviction_policy"),
        "average_final_return": summary.average_final_return,
        "average_final_completion": summary.average_final_completion,
        "mean_forgetting": summary.mean_forgetting,
        "mean_zero_shot_transfer": float(metrics_json["mean_zero_shot_transfer"]),
        "mean_transfer_vs_scratch": summary.mean_transfer_vs_scratch,
        "per_task_final_return": metrics_json["per_task_final_return"],
        "per_task_forgetting": metrics_json["per_task_forgetting"],
        "per_task_memory_counts": mem_stats.get("per_task_counts", {}),
        "memory_count": summary.memory_count,
        "memory_evicted_count": int(mem_stats["evicted_count"]),
        "memory_bytes_stored": summary.memory_bytes_stored,
        "replay_steps": summary.replay_steps,
        "total_env_steps": summary.total_env_steps,
        "wall_clock_sec": summary.wall_clock_sec,
        "phase1_task_a_return": float(summary.return_matrix[1][0]),
        "scratch_ab_mean_return": round(
            0.5 * (float(summary.scratch_returns[0]) + float(summary.scratch_returns[1])), 6
        ),
        "return_matrix": [list(r) for r in summary.return_matrix],
        "completion_matrix": [list(r) for r in summary.completion_matrix],
        "scratch_returns": list(summary.scratch_returns),
        "transition_digest": summary.transition_digest,
    }


def _aggregate_seed_rows(seed_rows: list[dict[str, Any]]) -> dict[str, Any]:
    task_ids = sorted({k for row in seed_rows for k in row["per_task_memory_counts"]})
    per_task_mem_means = {
        tid: round(
            statistics.mean(float(row["per_task_memory_counts"].get(tid, 0)) for row in seed_rows),
            3,
        )
        for tid in task_ids
    }
    return {
        "context_mode": seed_rows[0]["context_mode"],
        "eviction_policy": seed_rows[0]["eviction_policy"],
        "replay_interval": int(seed_rows[0]["replay_interval"]),
        "target_sync_steps": int(seed_rows[0]["target_sync_steps"]),
        "trunk_lr_scale": float(seed_rows[0]["trunk_lr_scale"]),
        "fc_in_learning_rate": seed_rows[0]["fc_in_learning_rate"],
        "parameter_count": _stat_block([float(r["parameter_count"]) for r in seed_rows]),
        "target_shadow_parameter_count": _stat_block(
            [float(r["target_shadow_parameter_count"]) for r in seed_rows]
        ),
        "average_final_return": _stat_block([r["average_final_return"] for r in seed_rows]),
        "average_final_completion": _stat_block([r["average_final_completion"] for r in seed_rows]),
        "mean_forgetting": _stat_block([r["mean_forgetting"] for r in seed_rows]),
        "mean_zero_shot_transfer": _stat_block([r["mean_zero_shot_transfer"] for r in seed_rows]),
        "mean_transfer_vs_scratch": _stat_block([r["mean_transfer_vs_scratch"] for r in seed_rows]),
        "phase1_task_a_return": _stat_block([r["phase1_task_a_return"] for r in seed_rows]),
        "scratch_ab_mean_return": _stat_block([r["scratch_ab_mean_return"] for r in seed_rows]),
        "memory_count": _stat_block([float(r["memory_count"]) for r in seed_rows]),
        "memory_evicted_count": _stat_block([float(r["memory_evicted_count"]) for r in seed_rows]),
        "per_task_memory_counts_mean": per_task_mem_means,
        "memory_bytes_stored": _stat_block([float(r["memory_bytes_stored"]) for r in seed_rows]),
        "replay_steps": _stat_block([float(r["replay_steps"]) for r in seed_rows]),
        "total_env_steps": _stat_block([float(r["total_env_steps"]) for r in seed_rows]),
        "wall_clock_sec": _stat_block([float(r["wall_clock_sec"]) for r in seed_rows]),
    }


def _compute_paired_deltas(per_condition_seeds: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    pairs = (
        (
            "snn_th_fifo_i10_trunk0_1_vs_trunk1_0",
            PRIMARY_CONDITION,
            CTRL_BEST_CONDITION,
        ),
        (
            "snn_th_fifo_i10_vs_i1_at_trunk0_1",
            PRIMARY_CONDITION,
            "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval1_trunk0_1",
        ),
        (
            "snn_th_fifo_i10_vs_no_memory_at_trunk0_1",
            PRIMARY_CONDITION,
            "snn_surrogate_task_head_no_memory_live_td_trunk0_1",
        ),
        (
            "snn_th_fifo_vs_reservoir_at_i10_trunk0_1",
            PRIMARY_CONDITION,
            "snn_surrogate_task_head_replay_reservoir_live_td_interval10_trunk0_1",
        ),
        (
            "snn_th_vs_onehot_fifo_at_i10_trunk0_1",
            PRIMARY_CONDITION,
            "snn_surrogate_onehot_replay_per_task_fifo_live_td_interval10_trunk0_1",
        ),
        (
            "snn_th_nomem_trunk0_1_vs_trunk1_0",
            "snn_surrogate_task_head_no_memory_live_td_trunk0_1",
            "snn_surrogate_task_head_no_memory_live_td_trunk1_0",
        ),
        (
            "linear_rate_th_fifo_i10_vs_i1",
            "linear_rate_task_head_replay_per_task_fifo_live_td_interval10",
            "linear_rate_task_head_replay_per_task_fifo_live_td_interval1",
        ),
    )
    deltas: dict[str, Any] = {}
    for label, cond_a, cond_b in pairs:
        if cond_a not in per_condition_seeds or cond_b not in per_condition_seeds:
            continue
        by_seed_a = {int(r["seed"]): r for r in per_condition_seeds[cond_a]}
        by_seed_b = {int(r["seed"]): r for r in per_condition_seeds[cond_b]}
        shared = sorted(set(by_seed_a) & set(by_seed_b))
        ret_diffs = [
            float(by_seed_a[s]["average_final_return"])
            - float(by_seed_b[s]["average_final_return"])
            for s in shared
        ]
        comp_diffs = [
            float(by_seed_a[s]["average_final_completion"])
            - float(by_seed_b[s]["average_final_completion"])
            for s in shared
        ]
        forget_diffs = [
            float(by_seed_b[s]["mean_forgetting"]) - float(by_seed_a[s]["mean_forgetting"])
            for s in shared
        ]
        deltas[label] = {
            "return_gain_a_minus_b": _stat_block(ret_diffs),
            "completion_gain_a_minus_b": _stat_block(comp_diffs),
            "forgetting_reduction_b_minus_a": _stat_block(forget_diffs),
        }
    return deltas


def _evaluate_preregistered_criteria(
    aggregates: dict[str, dict[str, Any]],
    repeatability: dict[str, Any],
    expected_conditions: list[str],
) -> dict[str, Any]:
    missing_conds = [c for c in expected_conditions if c not in aggregates]
    missing_reps = [r for r in REPEATABILITY_TARGETS if r not in repeatability]
    if missing_conds or missing_reps:
        return {
            "complete": False,
            "missing_conditions": missing_conds,
            "missing_repeatability": missing_reps,
        }

    tab = aggregates["tabular_q_onehot_replay_reservoir_balanced"]
    tab_ok = (
        float(tab["average_final_completion"]["mean"]) >= 0.75
        and float(tab["mean_forgetting"]["mean"]) <= 0.05
    )

    lin_nomem_ok = (
        float(aggregates["linear_rate_task_head_no_memory_live_td"]["mean_forgetting"]["mean"])
        == 0.0
    )
    lin_i10 = aggregates["linear_rate_task_head_replay_per_task_fifo_live_td_interval10"]
    lin_i10_ok = (
        float(lin_i10["mean_forgetting"]["mean"]) <= 0.15
        and float(lin_i10["average_final_completion"]["mean"]) >= 0.55
    )
    trunk_free_ok = lin_nomem_ok and lin_i10_ok

    prim = aggregates[PRIMARY_CONDITION]
    ctrl_best = aggregates[CTRL_BEST_CONDITION]
    ctrl_nomem_1 = aggregates["snn_surrogate_task_head_no_memory_live_td_trunk1_0"]
    ctrl_nomem_01 = aggregates["snn_surrogate_task_head_no_memory_live_td_trunk0_1"]
    ctrl_i1_01 = aggregates[
        "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval1_trunk0_1"
    ]

    prim_comp = float(prim["average_final_completion"]["mean"])
    prim_ret = float(prim["average_final_return"]["mean"])
    prim_forget = float(prim["mean_forgetting"]["mean"])
    repeat_pass = all(bool(entry["identical"]) for entry in repeatability.values())

    beats_ctrl_best = prim_comp > float(
        ctrl_best["average_final_completion"]["mean"]
    ) and prim_ret > float(ctrl_best["average_final_return"]["mean"])
    beats_nomem = (
        prim_comp > float(ctrl_nomem_1["average_final_completion"]["mean"])
        and prim_comp > float(ctrl_nomem_01["average_final_completion"]["mean"])
        and prim_ret > float(ctrl_nomem_1["average_final_return"]["mean"])
        and prim_ret > float(ctrl_nomem_01["average_final_return"]["mean"])
        and prim_forget < float(ctrl_nomem_1["mean_forgetting"]["mean"])
        and prim_forget < float(ctrl_nomem_01["mean_forgetting"]["mean"])
    )
    beats_i1_01 = (
        prim_comp > float(ctrl_i1_01["average_final_completion"]["mean"])
        and prim_ret > float(ctrl_i1_01["average_final_return"]["mean"])
        and prim_forget < float(ctrl_i1_01["mean_forgetting"]["mean"])
    )

    h3f_threshold_ok = prim_comp >= 0.70 and prim_forget <= 0.15 and prim_ret > 0.0
    overall_h3f_supported = (
        tab_ok
        and trunk_free_ok
        and h3f_threshold_ok
        and beats_ctrl_best
        and beats_nomem
        and beats_i1_01
        and repeat_pass
    )

    r10_drop = float(ctrl_best["phase1_task_a_return"]["mean"]) - float(
        prim["phase1_task_a_return"]["mean"]
    )
    scratch_ab_drop = float(ctrl_best["scratch_ab_mean_return"]["mean"]) - float(
        prim["scratch_ab_mean_return"]["mean"]
    )
    nomem_r10_drop = float(ctrl_nomem_1["phase1_task_a_return"]["mean"]) - float(
        ctrl_nomem_01["phase1_task_a_return"]["mean"]
    )
    outcome_c_under_plasticity = (
        r10_drop > 0.25 or scratch_ab_drop > 0.25 or nomem_r10_drop > 0.25
    ) and not overall_h3f_supported
    outcome_b_trunk_drift = (
        trunk_free_ok
        and not outcome_c_under_plasticity
        and not overall_h3f_supported
        and (prim_comp < 0.70 or prim_forget > 0.15)
    )

    if overall_h3f_supported:
        verdict = "H3f_supported"
    elif outcome_c_under_plasticity:
        verdict = "Outcome_C_trunk_under_plasticity"
    elif outcome_b_trunk_drift:
        verdict = "Outcome_B_unanchored_trunk_drift_persists"
    else:
        verdict = "Negative_or_inconclusive"

    return {
        "complete": True,
        "verdict": verdict,
        "tabular_q_parity_gate": tab_ok,
        "trunk_free_control_gate": trunk_free_ok,
        "linear_rate_no_memory_zero_forgetting": lin_nomem_ok,
        "linear_rate_fifo_interval10_passes": lin_i10_ok,
        "primary_condition": {
            "name": PRIMARY_CONDITION,
            "average_final_completion": prim_comp,
            "average_final_return": prim_ret,
            "mean_forgetting": prim_forget,
            "meets_thresholds": h3f_threshold_ok,
            "beats_trunk1_0_ctrl": beats_ctrl_best,
            "beats_no_memory_ctrls": beats_nomem,
            "beats_interval1_trunk0_1": beats_i1_01,
        },
        "acquisition_checks": {
            "phase1_task_a_drop_i10": round(r10_drop, 6),
            "scratch_ab_drop_i10": round(scratch_ab_drop, 6),
            "phase1_task_a_drop_no_memory": round(nomem_r10_drop, 6),
        },
        "repeatability_identical": repeat_pass,
        "overall_h3f_supported": overall_h3f_supported,
        "outcome_b_unanchored_trunk_drift_persists": outcome_b_trunk_drift,
        "outcome_c_trunk_under_plasticity": outcome_c_under_plasticity,
    }


def _write_summary_outputs(
    exp_dir: Path,
    report: dict[str, Any],
    ordered_conditions: list[str],
) -> tuple[Path, Path]:
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_path = exp_dir / "comparison_summary.json"
    summary_path.write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    csv_path = exp_dir / "comparison_summary.csv"
    aggregates = report["aggregates"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "condition",
                "context_mode",
                "eviction_policy",
                "replay_interval",
                "target_sync_steps",
                "trunk_lr_scale",
                "fc_in_learning_rate",
                "parameter_count_mean",
                "final_return_mean",
                "final_return_std",
                "final_completion_mean",
                "final_completion_std",
                "mean_forgetting_mean",
                "mean_forgetting_std",
                "transfer_vs_scratch_mean",
                "transfer_vs_scratch_std",
                "memory_count_mean",
                "evicted_count_mean",
                "bytes_stored_mean",
                "replay_steps_mean",
                "env_steps_mean",
                "wall_clock_sec_mean",
            ]
        )
        for cond_name in ordered_conditions:
            if cond_name not in aggregates:
                continue
            agg = aggregates[cond_name]
            writer.writerow(
                [
                    cond_name,
                    agg["context_mode"],
                    agg["eviction_policy"] or "none",
                    agg["replay_interval"],
                    agg["target_sync_steps"],
                    agg["trunk_lr_scale"],
                    agg["fc_in_learning_rate"] if agg["fc_in_learning_rate"] is not None else "",
                    agg["parameter_count"]["mean"],
                    agg["average_final_return"]["mean"],
                    agg["average_final_return"]["std"],
                    agg["average_final_completion"]["mean"],
                    agg["average_final_completion"]["std"],
                    agg["mean_forgetting"]["mean"],
                    agg["mean_forgetting"]["std"],
                    agg["mean_transfer_vs_scratch"]["mean"],
                    agg["mean_transfer_vs_scratch"]["std"],
                    agg["memory_count"]["mean"],
                    agg["memory_evicted_count"]["mean"],
                    agg["memory_bytes_stored"]["mean"],
                    agg["replay_steps"]["mean"],
                    agg["total_env_steps"]["mean"],
                    agg["wall_clock_sec"]["mean"],
                ]
            )
    return summary_path, csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run EXP-0012 Phase 2 Task-IL SNN trunk stabilization suite."
    )
    parser.add_argument(
        "--group",
        choices=GROUP_CHOICES,
        default="all",
        help="Subset of EXP-0012 to run and merge incrementally into artifacts/EXP-0012/.",
    )
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    repo_root = Path(__file__).resolve().parents[1]
    card_path = repo_root / "experiments" / "cards" / "EXP-0012-phase2-snn-trunk-stabilization.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    if card.get("status") not in ("approved", "complete"):
        raise RuntimeError(
            f"EXP-0012 card status must be 'approved' or 'complete', got {card.get('status')!r}."
        )

    groups, ctrl = _build_condition_groups(card)
    seeds: list[int] = [int(s) for s in card["seeds"]]
    episodes_per_phase = int(ctrl["episodes_per_phase"])
    eval_episodes = int(ctrl["eval_episodes_per_task"])
    tasks = default_continual_tasks()

    all_conditions = [cond for g in ORDERED_GROUPS for cond in groups[g]]
    ordered_names = [name for name, _ in all_conditions]
    cond_map = dict(all_conditions)

    output_dir = repo_root / "artifacts"
    exp_dir = output_dir / "EXP-0012"
    summary_path = exp_dir / "comparison_summary.json"
    existing: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    )
    per_condition_seeds: dict[str, list[dict[str, Any]]] = dict(
        existing.get("per_condition_seeds", {})
    )
    aggregates: dict[str, dict[str, Any]] = dict(existing.get("aggregates", {}))
    repeatability: dict[str, Any] = dict(existing.get("repeatability_check", {}))
    group_wall_clock: dict[str, float] = dict(existing.get("group_wall_clock_sec", {}))

    selected_groups = (*ORDERED_GROUPS, "repeatability") if args.group == "all" else (args.group,)

    for grp in selected_groups:
        t_grp_start = time.perf_counter()
        if grp == "repeatability":
            for target in REPEATABILITY_TARGETS:
                rep_a = run_continual_sequence(
                    cond_map[target],
                    experiment_id="EXP-0012",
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
                    experiment_id="EXP-0012",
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
                    "trunk_lr_scale": cond_map[target].trunk_lr_scale,
                    "run_a_average_final_return": rep_a.average_final_return,
                    "run_b_average_final_return": rep_b.average_final_return,
                    "run_a_average_final_completion": rep_a.average_final_completion,
                    "run_b_average_final_completion": rep_b.average_final_completion,
                    "run_a_mean_forgetting": rep_a.mean_forgetting,
                    "run_b_mean_forgetting": rep_b.mean_forgetting,
                    "run_a_memory_bytes_stored": rep_a.memory_bytes_stored,
                    "run_b_memory_bytes_stored": rep_b.memory_bytes_stored,
                    "run_a_replay_steps": rep_a.replay_steps,
                    "run_b_replay_steps": rep_b.replay_steps,
                    "run_a_total_env_steps": rep_a.total_env_steps,
                    "run_b_total_env_steps": rep_b.total_env_steps,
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
        else:
            with ProcessPoolExecutor(max_workers=len(seeds)) as pool:
                for cond_name, learner_cfg in groups[grp]:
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
                    agg = _aggregate_seed_rows(seed_rows)
                    aggregates[cond_name] = agg
                    print(
                        f"[EXP-0012:{grp}] {cond_name}: "
                        f"params={agg['parameter_count']['mean']:.0f}, "
                        f"trunk_scale={agg['trunk_lr_scale']}, "
                        f"int={agg['replay_interval']}, "
                        f"replay={agg['replay_steps']['mean']:.0f}/"
                        f"{agg['total_env_steps']['mean']:.0f}, "
                        f"ret={agg['average_final_return']['mean']:.4f}, "
                        f"comp={agg['average_final_completion']['mean']:.3f}, "
                        f"forget={agg['mean_forgetting']['mean']:.4f}, "
                        f"sec={agg['wall_clock_sec']['mean']:.2f}",
                        flush=True,
                    )
        group_wall_clock[grp] = round(time.perf_counter() - t_grp_start, 3)

    ordered_seeds = {
        name: per_condition_seeds[name] for name in ordered_names if name in per_condition_seeds
    }
    ordered_aggs = {name: aggregates[name] for name in ordered_names if name in aggregates}
    total_batch_sec = round(sum(group_wall_clock.values()), 3)
    criteria_eval = _evaluate_preregistered_criteria(ordered_aggs, repeatability, ordered_names)

    report = {
        "experiment_id": "EXP-0012",
        "protocol_paradigm": "Task-IL (opaque discrete task_id index conditioned)",
        "seeds": seeds,
        "episodes_per_phase": episodes_per_phase,
        "eval_episodes": eval_episodes,
        "tasks": [t.task_id for t in tasks],
        "group_wall_clock_sec": group_wall_clock,
        "total_batch_wall_clock_sec": total_batch_sec,
        "preregistered_criteria_evaluation": criteria_eval,
        "paired_deltas": _compute_paired_deltas(ordered_seeds),
        "repeatability_check": repeatability,
        "aggregates": ordered_aggs,
        "per_condition_seeds": ordered_seeds,
    }
    written_json, written_csv = _write_summary_outputs(exp_dir, report, ordered_names)
    print(
        f"Merged group={args.group} into {written_json} & {written_csv} "
        f"(total_sec={total_batch_sec}s); criteria={criteria_eval}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
