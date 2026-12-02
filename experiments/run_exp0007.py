"""Run preregistered M7 controlled evolution smoke evaluation (EXP-0007)."""

from __future__ import annotations

import json
import shutil
import statistics
from pathlib import Path
from typing import Any

from neurogenesis.config import LearnerConfig, MemoryConfig
from neurogenesis.curriculum import generate_heldout_eval_tasks
from neurogenesis.evolution import (
    CandidateMutationSpec,
    CandidateResourceLimits,
    RegressionGateConfig,
    evaluate_candidate_isolated,
    evaluate_regression_gates,
    initialize_promotion_ledger,
    record_candidate_evaluation,
)
from neurogenesis.experiments.continual import default_continual_tasks


def _frozen_incumbent() -> LearnerConfig:
    return LearnerConfig(
        kind="linear_rate",
        learning_rate=0.05,
        discount=0.95,
        epsilon=0.25,
        memory=MemoryConfig(
            capacity=192,
            eviction_policy="reservoir",
            replay_policy="task_balanced",
            replay_steps=0,
        ),
    )


def _candidate_specs() -> tuple[CandidateMutationSpec, ...]:
    limits = CandidateResourceLimits(
        max_wall_clock_sec=60.0,
        max_memory_mb=1024,
        max_total_env_steps=50_000,
    )
    return (
        CandidateMutationSpec(
            candidate_id="cand-rstdp-ablation",
            rationale=(
                "Switch to R-STDP plasticity to test regression gate on weak sparse-reward rule."
            ),
            mutations={
                "learner.kind": "snn_rstdp",
                "learner.learning_rate": 0.01,
                "learner.epsilon": 0.1,
                "learner.plasticity.eligibility_lr": 0.05,
                "learner.plasticity.tau_e_ms": 100.0,
                "learner.snn.hidden_size": 16,
                "learner.snn.num_steps": 4,
            },
            resource_limits=limits,
        ),
        CandidateMutationSpec(
            candidate_id="cand-rate-replay-lr",
            rationale="Increase linear_rate LR and enable replay_steps=2 with lower epsilon.",
            mutations={
                "learner.learning_rate": 0.15,
                "learner.epsilon": 0.05,
                "learner.memory.replay_steps": 2,
            },
            resource_limits=limits,
        ),
    )


def _rmtree_readonly(path: Path) -> None:
    def _handle_err(func: Any, target: str, _exc: BaseException) -> None:
        Path(target).chmod(0o644)
        func(target)

    shutil.rmtree(path, onexc=_handle_err)


def run_exp0007(
    artifact_root: str | Path = "artifacts/EXP-0007",
    *,
    seeds: tuple[int, ...] = (101, 102, 103),
    episodes_per_phase: int = 20,
    eval_episodes: int = 3,
) -> dict[str, Any]:
    """Execute EXP-0007 isolated candidate evaluation, regression gates, and repeatability check."""
    root = Path(artifact_root)
    if root.exists():
        _rmtree_readonly(root)
    root.mkdir(parents=True, exist_ok=True)

    incumbent = _frozen_incumbent()
    specs = _candidate_specs()
    train_tasks = default_continual_tasks()
    heldout_tasks = tuple(
        g.task_spec for g in generate_heldout_eval_tasks(3, base_seed=9000, split="test")
    )
    gates = RegressionGateConfig()

    ledger_path = root / "promotion_ledger.yaml"
    initial_ledger = initialize_promotion_ledger(
        ledger_path,
        incumbent_id="incumbent-m7-baseline",
        incumbent_config=incumbent,
    )
    initial_incumbent_id = str(initial_ledger["active_incumbent_id"])
    initial_incumbent_hash = str(initial_ledger["active_incumbent_hash"])

    per_seed_records: dict[str, list[dict[str, Any]]] = {spec.candidate_id: [] for spec in specs}
    for seed in seeds:
        for spec in specs:
            eval_res = evaluate_candidate_isolated(
                incumbent=incumbent,
                spec=spec,
                evolution_root=root / f"seed_{seed}",
                seed=seed,
                heldout_seed=9000,
                episodes_per_phase=episodes_per_phase,
                eval_episodes=eval_episodes,
                train_tasks=train_tasks,
                heldout_tasks=heldout_tasks,
                protected_paths=(ledger_path,),
            )
            gate_res = evaluate_regression_gates(eval_res, gates)
            event = record_candidate_evaluation(
                ledger_path, evaluation=eval_res, gate_result=gate_res
            )
            per_seed_records[spec.candidate_id].append(
                {
                    "evaluation": eval_res.to_dict(),
                    "gate": gate_res.to_dict(),
                    "ledger_status": event["status"],
                }
            )

    # Same-seed repeatability check on seed=101 (run-a vs run-b) for both candidates.
    repeatability: dict[str, Any] = {}
    for spec in specs:
        first_eval = next(
            r["evaluation"]
            for r in per_seed_records[spec.candidate_id]
            if r["evaluation"]["seed"] == seeds[0]
        )
        repeat_eval = evaluate_candidate_isolated(
            incumbent=incumbent,
            spec=spec,
            evolution_root=root / "repeat_check",
            seed=seeds[0],
            heldout_seed=9000,
            episodes_per_phase=episodes_per_phase,
            eval_episodes=eval_episodes,
            train_tasks=train_tasks,
            heldout_tasks=heldout_tasks,
            protected_paths=(ledger_path,),
        )
        repeatability[spec.candidate_id] = {
            "seed": seeds[0],
            "identical_return": first_eval["average_final_return"]
            == repeat_eval.average_final_return,
            "identical_completion": first_eval["average_final_completion"]
            == repeat_eval.average_final_completion,
            "identical_transition_digest": first_eval["transition_digest"]
            == repeat_eval.transition_digest,
            "identical_config_hash": first_eval["candidate_config_hash"]
            == repeat_eval.candidate_config_hash,
        }

    final_ledger = initialize_promotion_ledger(
        ledger_path,
        incumbent_id="incumbent-m7-baseline",
        incumbent_config=incumbent,
    )

    candidate_summaries: dict[str, Any] = {}
    for cid, rows in per_seed_records.items():
        returns = [float(r["evaluation"]["average_final_return"]) for r in rows]
        comps = [float(r["evaluation"]["average_final_completion"]) for r in rows]
        inc_returns = [float(r["evaluation"]["incumbent_final_return"]) for r in rows]
        inc_comps = [float(r["evaluation"]["incumbent_final_completion"]) for r in rows]
        rand_floors = [float(r["evaluation"]["random_completion_floor"]) for r in rows]
        statuses = [str(r["ledger_status"]) for r in rows]
        candidate_summaries[cid] = {
            "mean_final_return": round(statistics.mean(returns), 6),
            "std_final_return": round(statistics.stdev(returns), 6) if len(returns) > 1 else 0.0,
            "mean_final_completion": round(statistics.mean(comps), 6),
            "std_final_completion": round(statistics.stdev(comps), 6) if len(comps) > 1 else 0.0,
            "mean_incumbent_return": round(statistics.mean(inc_returns), 6),
            "mean_incumbent_completion": round(statistics.mean(inc_comps), 6),
            "mean_random_completion_floor": round(statistics.mean(rand_floors), 6),
            "per_seed_statuses": statuses,
            "proposed_count": statuses.count("proposed"),
            "rejected_count": statuses.count("rejected"),
            "runs": rows,
        }

    summary = {
        "experiment_id": "EXP-0007",
        "seeds": list(seeds),
        "episodes_per_phase": episodes_per_phase,
        "eval_episodes": eval_episodes,
        "active_incumbent_id_before": initial_incumbent_id,
        "active_incumbent_hash_before": initial_incumbent_hash,
        "active_incumbent_id_after": final_ledger["active_incumbent_id"],
        "active_incumbent_hash_after": final_ledger["active_incumbent_hash"],
        "incumbent_unchanged": (
            final_ledger["active_incumbent_id"] == initial_incumbent_id
            and final_ledger["active_incumbent_hash"] == initial_incumbent_hash
        ),
        "candidates": candidate_summaries,
        "repeatability": repeatability,
        "promotion_ledger_path": str(ledger_path),
    }
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


if __name__ == "__main__":
    out = run_exp0007()
    print(
        json.dumps(
            {
                "experiment_id": out["experiment_id"],
                "incumbent_unchanged": out["incumbent_unchanged"],
                "repeatability": out["repeatability"],
                "candidates": {
                    cid: {
                        "mean_final_return": c["mean_final_return"],
                        "mean_final_completion": c["mean_final_completion"],
                        "mean_incumbent_completion": c["mean_incumbent_completion"],
                        "per_seed_statuses": c["per_seed_statuses"],
                    }
                    for cid, c in out["candidates"].items()
                },
            },
            indent=2,
        )
    )
