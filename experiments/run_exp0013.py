"""Run preregistered Phase 2 Task-IL post-Phase-0 trunk consolidation experiment (EXP-0013)."""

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
    "snn_unconsolidated_ctrl",
    "snn_step0_slow_ctrl",
    "snn_post_phase0_consolidation",
    "repeatability",
    "all",
)
ORDERED_GROUPS: tuple[str, ...] = (
    "fast",
    "snn_unconsolidated_ctrl",
    "snn_step0_slow_ctrl",
    "snn_post_phase0_consolidation",
)
REPEATABILITY_TARGETS: tuple[str, ...] = (
    "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_postp0_trunk0_1",
    "snn_surrogate_task_head_replay_reservoir_live_td_interval10_postp0_trunk0_1",
)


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
    replay_interval_snn = int(ctrl["replay_interval_snn_and_linear_replay"])
    replay_interval_tab = int(ctrl["replay_interval_tabular_q"])
    target_sync_steps = int(ctrl["target_sync_steps"])
    discount = float(ctrl["discount"])
    epsilon = float(ctrl["epsilon"])
    schedules = ctrl["trunk_schedule_values"]

    mem_configs: dict[tuple[str, int], MemoryConfig] = {
        (eviction, interval): MemoryConfig(
            capacity=capacity,
            eviction_policy=eviction,  # type: ignore[arg-type]
            replay_policy=replay_policy,  # type: ignore[arg-type]
            replay_steps=replay_steps,
            replay_interval=interval,
        )
        for eviction, interval in (
            ("reservoir", replay_interval_tab),
            ("per_task_fifo", replay_interval_snn),
            ("reservoir", replay_interval_snn),
        )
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
        "context": ctx_task_head,
        "target_sync_steps": target_sync_steps,
    }

    def _snn_triad(tag: str, schedule: dict[str, Any]) -> list[tuple[str, LearnerConfig]]:
        t_scale = float(schedule["trunk_lr_scale"])
        post_scale = float(schedule["post_phase0_trunk_lr_scale"])
        return [
            (
                f"snn_surrogate_task_head_no_memory_live_td_{tag}",
                LearnerConfig(
                    **snn_base,
                    memory=None,
                    trunk_lr_scale=t_scale,
                    post_phase0_trunk_lr_scale=post_scale,
                ),
            ),
            (
                f"snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_{tag}",
                LearnerConfig(
                    **snn_base,
                    memory=mem_configs[("per_task_fifo", replay_interval_snn)],
                    trunk_lr_scale=t_scale,
                    post_phase0_trunk_lr_scale=post_scale,
                ),
            ),
            (
                f"snn_surrogate_task_head_replay_reservoir_live_td_interval10_{tag}",
                LearnerConfig(
                    **snn_base,
                    memory=mem_configs[("reservoir", replay_interval_snn)],
                    trunk_lr_scale=t_scale,
                    post_phase0_trunk_lr_scale=post_scale,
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
                    memory=mem_configs[("reservoir", replay_interval_tab)],
                ),
            ),
            (
                "linear_rate_task_head_no_memory_live_td",
                LearnerConfig(**lin_kwargs, memory=None),
            ),
            (
                "linear_rate_task_head_replay_per_task_fifo_live_td_interval10",
                LearnerConfig(
                    **lin_kwargs,
                    memory=mem_configs[("per_task_fifo", replay_interval_snn)],
                ),
            ),
            (
                "linear_rate_task_head_replay_reservoir_live_td_interval10",
                LearnerConfig(
                    **lin_kwargs,
                    memory=mem_configs[("reservoir", replay_interval_snn)],
                ),
            ),
        ],
        "snn_unconsolidated_ctrl": _snn_triad("trunk1_0", schedules["unconsolidated"]),
        "snn_step0_slow_ctrl": _snn_triad("step0_trunk0_1", schedules["step0_slow"]),
        "snn_post_phase0_consolidation": _snn_triad(
            "postp0_trunk0_1", schedules["post_phase0_slow"]
        ),
    }
    return groups, ctrl


def _run_one_seed(args: tuple[str, LearnerConfig, int, int, int, str, str]) -> dict[str, Any]:
    cond_name, learner_cfg, seed, episodes_per_phase, eval_episodes, out_str, root_str = args
    torch.set_num_threads(1)
    tasks = default_continual_tasks()
    summary = run_continual_sequence(
        learner_cfg,
        experiment_id="EXP-0013",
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
    if learner_cfg.kind == "snn_surrogate":
        phase0_fc_in_lr: float | None = round(
            learner_cfg.learning_rate * learner_cfg.trunk_lr_scale, 8
        )
        post_scale = (
            learner_cfg.post_phase0_trunk_lr_scale
            if learner_cfg.post_phase0_trunk_lr_scale != 1.0
            else learner_cfg.trunk_lr_scale
        )
        post_phase0_fc_in_lr: float | None = round(learner_cfg.learning_rate * post_scale, 8)
    else:
        phase0_fc_in_lr = None
        post_phase0_fc_in_lr = None

    return {
        "seed": seed,
        "parameter_count": summary.parameter_count,
        "target_shadow_parameter_count": int(metrics_json.get("target_shadow_parameter_count", 0)),
        "target_sync_steps": learner_cfg.target_sync_steps,
        "trunk_lr_scale": learner_cfg.trunk_lr_scale,
        "post_phase0_trunk_lr_scale": learner_cfg.post_phase0_trunk_lr_scale,
        "phase0_fc_in_learning_rate": phase0_fc_in_lr,
        "post_phase0_fc_in_learning_rate": post_phase0_fc_in_lr,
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
        "phase2_task_b_return": float(summary.return_matrix[2][1]),
        "phase3_task_c_return": float(summary.return_matrix[3][2]),
        "task_bc_post_phase_mean_return": round(
            0.5 * (float(summary.return_matrix[2][1]) + float(summary.return_matrix[3][2])), 6
        ),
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
        "post_phase0_trunk_lr_scale": float(seed_rows[0]["post_phase0_trunk_lr_scale"]),
        "phase0_fc_in_learning_rate": seed_rows[0]["phase0_fc_in_learning_rate"],
        "post_phase0_fc_in_learning_rate": seed_rows[0]["post_phase0_fc_in_learning_rate"],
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
        "phase2_task_b_return": _stat_block([r["phase2_task_b_return"] for r in seed_rows]),
        "phase3_task_c_return": _stat_block([r["phase3_task_c_return"] for r in seed_rows]),
        "task_bc_post_phase_mean_return": _stat_block(
            [r["task_bc_post_phase_mean_return"] for r in seed_rows]
        ),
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
        # (a) post_phase0=0.1 vs unconsolidated 1.0 within each coverage arm
        (
            "postp0_vs_unconsolidated_no_memory",
            "snn_surrogate_task_head_no_memory_live_td_postp0_trunk0_1",
            "snn_surrogate_task_head_no_memory_live_td_trunk1_0",
        ),
        (
            "postp0_vs_unconsolidated_per_task_fifo_i10",
            "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_postp0_trunk0_1",
            "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk1_0",
        ),
        (
            "postp0_vs_unconsolidated_reservoir_i10",
            "snn_surrogate_task_head_replay_reservoir_live_td_interval10_postp0_trunk0_1",
            "snn_surrogate_task_head_replay_reservoir_live_td_interval10_trunk1_0",
        ),
        # (b) post_phase0=0.1 vs step0=0.1 within each coverage arm
        (
            "postp0_vs_step0_no_memory",
            "snn_surrogate_task_head_no_memory_live_td_postp0_trunk0_1",
            "snn_surrogate_task_head_no_memory_live_td_step0_trunk0_1",
        ),
        (
            "postp0_vs_step0_per_task_fifo_i10",
            "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_postp0_trunk0_1",
            "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_step0_trunk0_1",
        ),
        (
            "postp0_vs_step0_reservoir_i10",
            "snn_surrogate_task_head_replay_reservoir_live_td_interval10_postp0_trunk0_1",
            "snn_surrogate_task_head_replay_reservoir_live_td_interval10_step0_trunk0_1",
        ),
        # (c) reservoir vs per_task_fifo within each trunk schedule + linear_rate
        (
            "reservoir_vs_fifo_trunk1_0",
            "snn_surrogate_task_head_replay_reservoir_live_td_interval10_trunk1_0",
            "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk1_0",
        ),
        (
            "reservoir_vs_fifo_step0_trunk0_1",
            "snn_surrogate_task_head_replay_reservoir_live_td_interval10_step0_trunk0_1",
            "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_step0_trunk0_1",
        ),
        (
            "reservoir_vs_fifo_postp0_trunk0_1",
            "snn_surrogate_task_head_replay_reservoir_live_td_interval10_postp0_trunk0_1",
            "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_postp0_trunk0_1",
        ),
        (
            "linear_rate_reservoir_vs_fifo_i10",
            "linear_rate_task_head_replay_reservoir_live_td_interval10",
            "linear_rate_task_head_replay_per_task_fifo_live_td_interval10",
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


def _evaluate_arm(
    arm: dict[str, Any],
    matched_ctrl: dict[str, Any],
    nomem_postp0: dict[str, Any],
) -> dict[str, Any]:
    comp = float(arm["average_final_completion"]["mean"])
    ret = float(arm["average_final_return"]["mean"])
    forget = float(arm["mean_forgetting"]["mean"])
    thresholds_ok = comp >= 0.70 and forget <= 0.15 and ret > 0.0
    beats_ctrl = ret > float(matched_ctrl["average_final_return"]["mean"]) and comp > float(
        matched_ctrl["average_final_completion"]["mean"]
    )
    beats_nomem = ret > float(nomem_postp0["average_final_return"]["mean"]) and comp > float(
        nomem_postp0["average_final_completion"]["mean"]
    )
    task_b_drop = float(matched_ctrl["phase2_task_b_return"]["mean"]) - float(
        arm["phase2_task_b_return"]["mean"]
    )
    task_c_drop = float(matched_ctrl["phase3_task_c_return"]["mean"]) - float(
        arm["phase3_task_c_return"]["mean"]
    )
    task_bc_drop = float(matched_ctrl["task_bc_post_phase_mean_return"]["mean"]) - float(
        arm["task_bc_post_phase_mean_return"]["mean"]
    )
    comp_below_ctrl = comp < float(matched_ctrl["average_final_completion"]["mean"])
    return {
        "average_final_completion": comp,
        "average_final_return": ret,
        "mean_forgetting": forget,
        "meets_thresholds": thresholds_ok,
        "beats_matched_trunk1_0_ctrl": beats_ctrl,
        "beats_postp0_no_memory": beats_nomem,
        "passes_all_arm_criteria": thresholds_ok and beats_ctrl and beats_nomem,
        "task_b_return_drop_vs_trunk1_0": round(task_b_drop, 6),
        "task_c_return_drop_vs_trunk1_0": round(task_c_drop, 6),
        "task_bc_mean_drop_vs_trunk1_0": round(task_bc_drop, 6),
        "completion_below_matched_trunk1_0": comp_below_ctrl,
    }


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
    lin_fifo = aggregates["linear_rate_task_head_replay_per_task_fifo_live_td_interval10"]
    lin_res = aggregates["linear_rate_task_head_replay_reservoir_live_td_interval10"]
    lin_fifo_ok = (
        float(lin_fifo["mean_forgetting"]["mean"]) <= 0.15
        and float(lin_fifo["average_final_completion"]["mean"]) >= 0.55
    )
    lin_res_ok = (
        float(lin_res["mean_forgetting"]["mean"]) <= 0.15
        and float(lin_res["average_final_completion"]["mean"]) >= 0.55
    )
    trunk_free_ok = lin_nomem_ok and lin_fifo_ok and lin_res_ok

    nomem_1 = aggregates["snn_surrogate_task_head_no_memory_live_td_trunk1_0"]
    nomem_step0 = aggregates["snn_surrogate_task_head_no_memory_live_td_step0_trunk0_1"]
    nomem_postp0 = aggregates["snn_surrogate_task_head_no_memory_live_td_postp0_trunk0_1"]

    r10_postp0 = float(nomem_postp0["phase1_task_a_return"]["mean"])
    r10_trunk1 = float(nomem_1["phase1_task_a_return"]["mean"])
    r10_step0 = float(nomem_step0["phase1_task_a_return"]["mean"])
    phase0_gate_ok = abs(r10_postp0 - r10_trunk1) <= 0.10 and (r10_postp0 - r10_step0) > 0.25

    fifo_1 = aggregates["snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_trunk1_0"]
    res_1 = aggregates["snn_surrogate_task_head_replay_reservoir_live_td_interval10_trunk1_0"]
    fifo_postp0 = aggregates[
        "snn_surrogate_task_head_replay_per_task_fifo_live_td_interval10_postp0_trunk0_1"
    ]
    res_postp0 = aggregates[
        "snn_surrogate_task_head_replay_reservoir_live_td_interval10_postp0_trunk0_1"
    ]

    fifo_eval = _evaluate_arm(fifo_postp0, fifo_1, nomem_postp0)
    res_eval = _evaluate_arm(res_postp0, res_1, nomem_postp0)
    repeat_pass = len(repeatability) == len(REPEATABILITY_TARGETS) and all(
        bool(entry["identical"]) for entry in repeatability.values()
    )

    h3g_supported = (
        tab_ok
        and trunk_free_ok
        and phase0_gate_ok
        and repeat_pass
        and (fifo_eval["passes_all_arm_criteria"] or res_eval["passes_all_arm_criteria"])
    )

    fifo_comp_below_0587 = float(fifo_postp0["average_final_completion"]["mean"]) < 0.587
    outcome_c = not h3g_supported and (
        float(fifo_eval["task_b_return_drop_vs_trunk1_0"]) > 0.25
        or float(fifo_eval["task_c_return_drop_vs_trunk1_0"]) > 0.25
        or float(res_eval["task_b_return_drop_vs_trunk1_0"]) > 0.25
        or float(res_eval["task_c_return_drop_vs_trunk1_0"]) > 0.25
        or fifo_comp_below_0587
        or bool(res_eval["completion_below_matched_trunk1_0"])
    )
    outcome_b = (
        not h3g_supported
        and not outcome_c
        and phase0_gate_ok
        and not bool(fifo_eval["meets_thresholds"])
        and not bool(res_eval["meets_thresholds"])
    )

    if h3g_supported:
        if fifo_eval["passes_all_arm_criteria"] and res_eval["passes_all_arm_criteria"]:
            verdict = "H3g_supported_Case_A_consolidation_sufficient"
        elif res_eval["passes_all_arm_criteria"] and not fifo_eval["meets_thresholds"]:
            res_ctrl_failed = (
                float(res_1["mean_forgetting"]["mean"]) > 0.15
                or float(res_1["average_final_completion"]["mean"]) < 0.70
            )
            verdict = (
                "H3g_supported_Case_B_consolidation_plus_coverage_synergy"
                if res_ctrl_failed
                else "H3g_supported_reservoir_only"
            )
        else:
            verdict = "H3g_supported"
    elif outcome_c:
        verdict = "Outcome_C_late_task_under_plasticity"
    elif outcome_b:
        verdict = "Outcome_B_unanchored_trunk_drift_persists"
    else:
        verdict = "Negative_or_inconclusive"

    return {
        "complete": True,
        "verdict": verdict,
        "tabular_q_parity_gate": tab_ok,
        "trunk_free_control_gate": trunk_free_ok,
        "linear_rate_no_memory_zero_forgetting": lin_nomem_ok,
        "linear_rate_fifo_interval10_passes": lin_fifo_ok,
        "linear_rate_reservoir_interval10_passes": lin_res_ok,
        "snn_h3g_phase0_gate": phase0_gate_ok,
        "phase0_checks": {
            "no_memory_postp0_r10": r10_postp0,
            "no_memory_trunk1_0_r10": r10_trunk1,
            "no_memory_step0_r10": r10_step0,
            "abs_diff_vs_trunk1_0": round(abs(r10_postp0 - r10_trunk1), 6),
            "gain_over_step0": round(r10_postp0 - r10_step0, 6),
        },
        "primary_arms": {
            "per_task_fifo_postp0_trunk0_1": fifo_eval,
            "reservoir_postp0_trunk0_1": res_eval,
        },
        "repeatability_identical": repeat_pass,
        "overall_h3g_supported": h3g_supported,
        "outcome_b_unanchored_trunk_drift_persists": outcome_b,
        "outcome_c_late_task_under_plasticity": outcome_c,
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
                "post_phase0_trunk_lr_scale",
                "phase0_fc_in_learning_rate",
                "post_phase0_fc_in_learning_rate",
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
            p0_lr = agg["phase0_fc_in_learning_rate"]
            post_lr = agg["post_phase0_fc_in_learning_rate"]
            writer.writerow(
                [
                    cond_name,
                    agg["context_mode"],
                    agg["eviction_policy"] or "none",
                    agg["replay_interval"],
                    agg["target_sync_steps"],
                    agg["trunk_lr_scale"],
                    agg["post_phase0_trunk_lr_scale"],
                    p0_lr if p0_lr is not None else "",
                    post_lr if post_lr is not None else "",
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
        description="Run EXP-0013 Phase 2 Task-IL post-Phase-0 trunk consolidation suite."
    )
    parser.add_argument(
        "--group",
        choices=GROUP_CHOICES,
        default="all",
        help="Subset of EXP-0013 to run and merge incrementally into artifacts/EXP-0013/.",
    )
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    repo_root = Path(__file__).resolve().parents[1]
    card_path = (
        repo_root
        / "experiments"
        / "cards"
        / "EXP-0013-phase2-trunk-consolidation-and-coverage.yaml"
    )
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    if card.get("status") not in ("approved", "complete"):
        raise RuntimeError(
            f"EXP-0013 card status must be 'approved' or 'complete', got {card.get('status')!r}."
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
    exp_dir = output_dir / "EXP-0013"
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
                    experiment_id="EXP-0013",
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
                    experiment_id="EXP-0013",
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
                    "post_phase0_trunk_lr_scale": cond_map[target].post_phase0_trunk_lr_scale,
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
                        f"[EXP-0013:{grp}] {cond_name}: "
                        f"params={agg['parameter_count']['mean']:.0f}, "
                        f"sched={agg['trunk_lr_scale']}->{agg['post_phase0_trunk_lr_scale']}, "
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
        "experiment_id": "EXP-0013",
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
