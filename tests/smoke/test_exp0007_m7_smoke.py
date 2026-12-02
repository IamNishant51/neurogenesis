"""Smoke tests for EXP-0007 card/report and M7 proposed + rejected deterministic paths (T072)."""

from __future__ import annotations

from pathlib import Path

import yaml

from neurogenesis.config import LearnerConfig, MemoryConfig, SNNConfig
from neurogenesis.evolution import (
    CandidateMutationSpec,
    CandidateResourceLimits,
    RegressionGateConfig,
    evaluate_candidate_isolated,
    evaluate_regression_gates,
    initialize_promotion_ledger,
    record_candidate_evaluation,
)


def test_exp0007_card_and_report_exist_with_required_protocol_fields() -> None:
    card = yaml.safe_load(
        Path("experiments/cards/EXP-0007-m7-controlled-evolution.yaml").read_text(encoding="utf-8")
    )
    for key in (
        "id",
        "status",
        "question",
        "hypothesis",
        "baselines",
        "primary_metrics",
        "seeds",
        "analysis_plan",
    ):
        assert key in card
    assert card["status"] == "complete"
    assert Path("experiments/reports/EXP-0007-m7-controlled-evolution.md").is_file()


def test_deterministic_smoke_shows_rejected_and_proposed_without_promotion(tmp_path: Path) -> None:
    # Non-plastic fixed-weight SNN incumbent; one candidate fails gates, another reaches 'proposed'.
    weak_incumbent = LearnerConfig(
        kind="snn_fixed",
        learning_rate=0.01,
        discount=0.95,
        epsilon=0.45,
        snn=SNNConfig(hidden_size=8, num_steps=4),
        memory=MemoryConfig(
            capacity=128,
            eviction_policy="reservoir",
            replay_policy="task_balanced",
            replay_steps=0,
        ),
    )
    ledger_path = tmp_path / "promotion_ledger.yaml"
    ledger = initialize_promotion_ledger(
        ledger_path,
        incumbent_id="snn-fixed-baseline-v0",
        incumbent_config=weak_incumbent,
    )
    initial_hash = ledger["active_incumbent_hash"]

    limits = CandidateResourceLimits(max_wall_clock_sec=60.0, max_total_env_steps=20_000)
    rejected_spec = CandidateMutationSpec(
        candidate_id="cand-smoke-rejected",
        mutations={"learner.kind": "snn_rstdp", "learner.epsilon": 0.5},
        resource_limits=limits,
    )
    proposed_spec = CandidateMutationSpec(
        candidate_id="cand-smoke-proposed",
        mutations={
            "learner.kind": "linear_rate",
            "learner.learning_rate": 0.05,
            "learner.epsilon": 0.25,
        },
        resource_limits=limits,
    )
    gates = RegressionGateConfig()

    rej_eval = evaluate_candidate_isolated(
        incumbent=weak_incumbent,
        spec=rejected_spec,
        evolution_root=tmp_path / "run_a",
        seed=102,
        episodes_per_phase=20,
        eval_episodes=3,
        protected_paths=(ledger_path,),
    )
    rej_gate = evaluate_regression_gates(rej_eval, gates)
    assert rej_gate.passed is False
    assert rej_gate.outcome_status == "rejected"
    record_candidate_evaluation(ledger_path, evaluation=rej_eval, gate_result=rej_gate)

    prop_eval_a = evaluate_candidate_isolated(
        incumbent=weak_incumbent,
        spec=proposed_spec,
        evolution_root=tmp_path / "run_a",
        seed=102,
        episodes_per_phase=20,
        eval_episodes=3,
        protected_paths=(ledger_path,),
    )
    prop_eval_b = evaluate_candidate_isolated(
        incumbent=weak_incumbent,
        spec=proposed_spec,
        evolution_root=tmp_path / "run_b",
        seed=102,
        episodes_per_phase=20,
        eval_episodes=3,
        protected_paths=(ledger_path,),
    )
    assert prop_eval_a.average_final_return == prop_eval_b.average_final_return
    assert prop_eval_a.average_final_completion == prop_eval_b.average_final_completion
    assert prop_eval_a.transition_digest == prop_eval_b.transition_digest
    assert prop_eval_a.candidate_config_hash == prop_eval_b.candidate_config_hash

    prop_gate = evaluate_regression_gates(prop_eval_a, gates)
    assert prop_gate.passed is True
    assert prop_gate.outcome_status == "proposed"
    rec = record_candidate_evaluation(ledger_path, evaluation=prop_eval_a, gate_result=prop_gate)
    assert rec["status"] == "proposed"

    after = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    assert after["active_incumbent_id"] == "snn-fixed-baseline-v0"
    assert after["active_incumbent_hash"] == initial_hash
