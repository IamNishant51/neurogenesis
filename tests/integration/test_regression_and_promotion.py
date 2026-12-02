"""Integration tests for M7 regression gates and manual promotion workflow (T072)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from neurogenesis.config import LearnerConfig, MemoryConfig
from neurogenesis.evolution import (
    EVALUATION_VERSION,
    CandidateEvaluationResult,
    PromotionWorkflowError,
    RegressionGateConfig,
    approve_candidate_promotion,
    evaluate_regression_gates,
    initialize_promotion_ledger,
    record_candidate_evaluation,
    reject_candidate,
    rollback_incumbent,
)


def _sample_incumbent() -> LearnerConfig:
    return LearnerConfig(
        kind="linear_rate",
        learning_rate=0.1,
        discount=0.95,
        epsilon=0.1,
        memory=MemoryConfig(
            capacity=128,
            eviction_policy="reservoir",
            replay_policy="task_balanced",
            replay_steps=1,
        ),
    )


def _passing_eval(tmp_path: Path, parent_hash: str) -> CandidateEvaluationResult:
    manifest = tmp_path / "cand_manifest.yaml"
    eval_file = tmp_path / "cand_eval.json"
    manifest.write_text("schema_version: 1\n", encoding="utf-8")
    eval_file.write_text("{}\n", encoding="utf-8")
    return CandidateEvaluationResult(
        candidate_id="cand-good-01",
        candidate_config_hash="b" * 64,
        parent_incumbent_hash=parent_hash,
        evaluation_version=EVALUATION_VERSION,
        seed=101,
        average_final_return=0.45,
        average_final_completion=0.67,
        mean_forgetting=0.12,
        mean_zero_shot_transfer=0.05,
        mean_transfer_vs_scratch=-0.02,
        heldout_unseen_return=-0.85,
        heldout_unseen_completion=0.0,
        random_completion_floor=0.0,
        incumbent_final_return=0.20,
        incumbent_final_completion=0.33,
        incumbent_heldout_unseen_completion=0.0,
        delta_return_vs_incumbent=0.25,
        delta_completion_vs_incumbent=0.34,
        delta_completion_vs_random=0.67,
        wall_clock_sec=0.4,
        incumbent_wall_clock_sec=0.4,
        total_env_steps=1800,
        parameter_count=40,
        incumbent_parameter_count=40,
        transition_digest="c" * 64,
        manifest_path=str(manifest),
        evaluation_path=str(eval_file),
        isolation_verified=True,
        tests_passed=True,
    )


def test_regression_gates_reject_failures_and_never_auto_promote(tmp_path: Path) -> None:
    incumbent = _sample_incumbent()
    ledger_path = tmp_path / "promotion_ledger.yaml"
    ledger = initialize_promotion_ledger(
        ledger_path,
        incumbent_id="incumbent-v0",
        incumbent_config=incumbent,
    )
    parent_hash = ledger["active_incumbent_hash"]
    good = _passing_eval(tmp_path, parent_hash)

    good_gate = evaluate_regression_gates(good)
    assert good_gate.passed is True
    assert good_gate.outcome_status == "proposed"
    recorded = record_candidate_evaluation(ledger_path, evaluation=good, gate_result=good_gate)
    assert recorded["status"] == "proposed"

    # Active incumbent MUST remain unchanged after passing gates.
    reloaded = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    assert reloaded["active_incumbent_id"] == "incumbent-v0"
    assert reloaded["active_incumbent_hash"] == parent_hash

    failure_cases = [
        replace(good, candidate_id="cand-reg-comp", delta_completion_vs_incumbent=-0.2),
        replace(good, candidate_id="cand-reg-ret", delta_return_vs_incumbent=-0.3),
        replace(good, candidate_id="cand-no-beat-rand", delta_completion_vs_random=0.0),
        replace(good, candidate_id="cand-unverified", isolation_verified=False),
        replace(good, candidate_id="cand-test-fail", tests_passed=False),
        replace(good, candidate_id="cand-no-prov", manifest_path=str(tmp_path / "missing.yaml")),
        replace(good, candidate_id="cand-slow", wall_clock_sec=5.0),
        replace(good, candidate_id="cand-huge", parameter_count=5000),
    ]
    gates = RegressionGateConfig()
    for bad in failure_cases:
        gate_res = evaluate_regression_gates(bad, gates)
        assert gate_res.passed is False
        assert gate_res.outcome_status == "rejected"
        assert gate_res.failure_reasons
        rec = record_candidate_evaluation(ledger_path, evaluation=bad, gate_result=gate_res)
        assert rec["status"] == "rejected"


def test_manual_promotion_requires_human_owner_and_supports_rejection_and_rollback(
    tmp_path: Path,
) -> None:
    incumbent = _sample_incumbent()
    ledger_path = tmp_path / "promotion_ledger.yaml"
    ledger = initialize_promotion_ledger(
        ledger_path,
        incumbent_id="incumbent-v0",
        incumbent_config=incumbent,
    )
    parent_hash = ledger["active_incumbent_hash"]
    good = _passing_eval(tmp_path, parent_hash)
    good_gate = evaluate_regression_gates(good)
    record_candidate_evaluation(ledger_path, evaluation=good, gate_result=good_gate)

    bad = replace(
        good,
        candidate_id="cand-bad-02",
        candidate_config_hash="d" * 64,
        delta_completion_vs_incumbent=-0.25,
    )
    bad_gate = evaluate_regression_gates(bad)
    record_candidate_evaluation(ledger_path, evaluation=bad, gate_result=bad_gate)

    # Automated or unauthorized approval must be blocked.
    for auto_actor in ("agent-runner", "system", "auto_promoter", "bot-ci", "controller"):
        with pytest.raises(PromotionWorkflowError, match="Automated actor"):
            approve_candidate_promotion(
                ledger_path,
                candidate_id="cand-good-01",
                owner_id=auto_actor,
                approval_phrase="APPROVE_PROMOTION",
                approval_note="Should fail",
            )

    with pytest.raises(PromotionWorkflowError, match="APPROVE_PROMOTION"):
        approve_candidate_promotion(
            ledger_path,
            candidate_id="cand-good-01",
            owner_id="owner-nishant",
            approval_phrase="yes",
            approval_note="Wrong phrase",
        )

    # Rejected candidate cannot be promoted even by owner.
    with pytest.raises(PromotionWorkflowError, match="only 'proposed'"):
        approve_candidate_promotion(
            ledger_path,
            candidate_id="cand-bad-02",
            owner_id="owner-nishant",
            approval_phrase="APPROVE_PROMOTION",
            approval_note="Cannot promote rejected",
        )

    # Explicit human owner promotion works and records provenance.
    promo = approve_candidate_promotion(
        ledger_path,
        candidate_id="cand-good-01",
        owner_id="owner-nishant",
        approval_phrase="APPROVE_PROMOTION",
        approval_note="Approved after reviewing EXP-0007 artifact bundle.",
    )
    assert promo["status"] == "promoted"
    after_promo = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    assert after_promo["active_incumbent_id"] == "cand-good-01"
    assert after_promo["active_incumbent_hash"] == "b" * 64

    # Explicit rollback restores previous incumbent cleanly and logs audit entry.
    rb = rollback_incumbent(
        ledger_path,
        owner_id="owner-nishant",
        reason="Reverting candidate pending follow-up seed sweep.",
    )
    assert rb["status"] == "rolled_back"
    assert rb["restored_incumbent_id"] == "incumbent-v0"
    assert rb["restored_incumbent_hash"] == parent_hash
    after_rb = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    assert after_rb["active_incumbent_id"] == "incumbent-v0"
    assert after_rb["active_incumbent_hash"] == parent_hash

    with pytest.raises(PromotionWorkflowError, match="not the latest promoted"):
        rollback_incumbent(ledger_path, owner_id="owner-nishant", reason="Second rollback invalid")

    # Manual rejection on a proposed candidate records rejection cleanly.
    second_prop = replace(good, candidate_id="cand-manual-reject", candidate_config_hash="e" * 64)
    record_candidate_evaluation(
        ledger_path,
        evaluation=second_prop,
        gate_result=evaluate_regression_gates(second_prop),
    )
    rej = reject_candidate(
        ledger_path,
        candidate_id="cand-manual-reject",
        reviewer_id="owner-nishant",
        reason="Insufficient margin across unseen validation tasks.",
    )
    assert rej["status"] == "rejected"
    final_ledger = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    assert final_ledger["active_incumbent_id"] == "incumbent-v0"
    assert [r["status"] for r in final_ledger["records"]] == [
        "proposed",
        "rejected",
        "promoted",
        "rolled_back",
        "proposed",
        "rejected",
    ]
