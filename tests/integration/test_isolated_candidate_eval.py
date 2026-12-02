"""Integration tests for M7 isolated candidate execution and independent evaluation (T071)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from neurogenesis.config import LearnerConfig, MemoryConfig, SNNConfig
from neurogenesis.curriculum import generate_heldout_eval_tasks
from neurogenesis.evolution import (
    CandidateIsolationError,
    CandidateMutationSpec,
    CandidateResourceLimits,
    apply_candidate_mutation,
    build_isolated_worker_env,
    evaluate_candidate_isolated,
    score_worker_outputs_independently,
)
from neurogenesis.experiments.continual import default_continual_tasks
from neurogenesis.experiments.manifest import file_sha256


def _frozen_incumbent() -> LearnerConfig:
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


def test_isolated_worker_env_strips_credentials_and_blocks_sockets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret_do_not_leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")

    ws = tmp_path / "cand_ws"
    env = build_isolated_worker_env(ws)
    for forbidden in ("GITHUB_TOKEN", "OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY"):
        assert forbidden not in env
    assert env["NEUROGENESIS_ISOLATED_WORKER"] == "1"
    assert env["NEUROGENESIS_NETWORK_DISABLED"] == "1"
    assert Path(env["HOME"]) == (ws / "tmp").resolve()
    assert Path(env["USERPROFILE"]) == (ws / "tmp").resolve()

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import socket; "
                "from neurogenesis.evolution_worker import _disable_network_sockets; "
                "_disable_network_sockets(); "
                "socket.socket()"
            ),
        ],
        cwd=str(ws),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode != 0
    assert "Network access is disabled" in probe.stderr


def test_isolated_execution_keeps_incumbent_frozen_and_reproduces_deterministically(
    tmp_path: Path,
) -> None:
    incumbent = _frozen_incumbent()
    incumbent_repr = repr(incumbent)
    promotion_ledger = tmp_path / "promotion_ledger.yaml"
    promotion_ledger.write_text("active_incumbent: baseline\n", encoding="utf-8")
    ledger_hash_before = file_sha256(promotion_ledger)

    spec = CandidateMutationSpec(
        candidate_id="cand-lr-bump",
        mutations={"learner.learning_rate": 0.2, "learner.memory.replay_steps": 2},
        resource_limits=CandidateResourceLimits(
            max_wall_clock_sec=60.0, max_total_env_steps=20_000
        ),
    )

    res_a = evaluate_candidate_isolated(
        incumbent=incumbent,
        spec=spec,
        evolution_root=tmp_path / "run_a",
        seed=101,
        episodes_per_phase=6,
        eval_episodes=2,
        protected_paths=(promotion_ledger,),
    )
    res_b = evaluate_candidate_isolated(
        incumbent=incumbent,
        spec=spec,
        evolution_root=tmp_path / "run_b",
        seed=101,
        episodes_per_phase=6,
        eval_episodes=2,
        protected_paths=(promotion_ledger,),
    )

    assert repr(incumbent) == incumbent_repr
    assert file_sha256(promotion_ledger) == ledger_hash_before
    assert res_a.isolation_verified is True
    assert res_a.candidate_config_hash == res_b.candidate_config_hash
    assert res_a.transition_digest == res_b.transition_digest
    assert res_a.average_final_return == res_b.average_final_return
    assert res_a.average_final_completion == res_b.average_final_completion
    assert res_a.heldout_unseen_completion == res_b.heldout_unseen_completion

    job_path = tmp_path / "run_a" / "workspaces" / "cand-lr-bump-seed101" / "input" / "job.json"
    job_raw = json.loads(job_path.read_text(encoding="utf-8"))
    assert job_raw["split"] == "train"
    assert "heldout_tasks" not in job_raw
    assert "promotion_state" not in job_raw


def test_independent_evaluator_ignores_falsified_metrics_and_catches_tampered_checksums(
    tmp_path: Path,
) -> None:
    incumbent = LearnerConfig(
        kind="snn_surrogate",
        learning_rate=0.01,
        snn=SNNConfig(hidden_size=8, num_steps=4),
        memory=MemoryConfig(capacity=64, replay_steps=1),
    )
    spec = CandidateMutationSpec(
        candidate_id="cand-snn-check",
        mutations={"learner.learning_rate": 0.02},
        resource_limits=CandidateResourceLimits(max_wall_clock_sec=60.0),
    )
    train_tasks = default_continual_tasks()
    heldout_tasks = tuple(
        g.task_spec for g in generate_heldout_eval_tasks(3, base_seed=9000, split="test")
    )

    eval_res = evaluate_candidate_isolated(
        incumbent=incumbent,
        spec=spec,
        evolution_root=tmp_path,
        seed=77,
        episodes_per_phase=4,
        eval_episodes=2,
        train_tasks=train_tasks,
        heldout_tasks=heldout_tasks,
    )

    outputs_dir = tmp_path / "workspaces" / "cand-snn-check-seed77" / "outputs"
    report_path = outputs_dir / "worker_report.json"
    checksums_path = outputs_dir / "worker_checksums.sha256"

    # Inject a bogus high score claim into worker_report.json and update its own sha256 line
    # (simulating an untrusted worker inflating self-reported metrics).
    report_obj = json.loads(report_path.read_text(encoding="utf-8"))
    report_obj["claimed_heldout_completion"] = 1.0
    report_obj["claimed_average_final_return"] = 999.0
    report_path.write_text(json.dumps(report_obj, indent=2) + "\n", encoding="utf-8")
    new_lines: list[str] = []
    for p in sorted(outputs_dir.rglob("*")):
        if p.is_file() and p != checksums_path:
            new_lines.append(f"{file_sha256(p)}  {p.relative_to(outputs_dir).as_posix()}")
    checksums_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    # Evaluator recomputes metrics strictly from checkpoints and matches initial independent scores.
    cand_cfg, _ = apply_candidate_mutation(incumbent, spec)
    recomputed = score_worker_outputs_independently(
        outputs_dir=outputs_dir,
        learner_cfg=cand_cfg,
        train_tasks=train_tasks,
        heldout_tasks=heldout_tasks,
        seed=77,
        eval_episodes=2,
        limits=spec.resource_limits,
    )
    assert recomputed["metrics"]["average_final_return"] == eval_res.average_final_return
    assert recomputed["heldout_unseen_completion"] == eval_res.heldout_unseen_completion

    # Tampering with checkpoint without matching checksum must be rejected.
    ckpt_file = outputs_dir / report_obj["checkpoint_paths"]["phase_3"]
    ckpt_file.write_bytes(b"corrupted")
    with pytest.raises(CandidateIsolationError, match="Checksum mismatch"):
        score_worker_outputs_independently(
            outputs_dir=outputs_dir,
            learner_cfg=cand_cfg,
            train_tasks=train_tasks,
            heldout_tasks=heldout_tasks,
            seed=77,
            eval_episodes=2,
            limits=spec.resource_limits,
        )


def test_resource_limits_reject_step_overrun_and_timeout(tmp_path: Path) -> None:
    incumbent = _frozen_incumbent()
    step_capped = CandidateMutationSpec(
        candidate_id="cand-step-cap",
        mutations={"learner.learning_rate": 0.15},
        resource_limits=CandidateResourceLimits(max_wall_clock_sec=30.0, max_total_env_steps=5),
    )
    with pytest.raises(CandidateIsolationError, match="max_total_env_steps"):
        evaluate_candidate_isolated(
            incumbent=incumbent,
            spec=step_capped,
            evolution_root=tmp_path / "stepcap",
            seed=11,
            episodes_per_phase=4,
            eval_episodes=2,
        )

    time_capped = CandidateMutationSpec(
        candidate_id="cand-timeout",
        mutations={"learner.learning_rate": 0.15},
        resource_limits=CandidateResourceLimits(
            max_wall_clock_sec=0.01, max_total_env_steps=50_000
        ),
    )
    with pytest.raises(CandidateIsolationError, match="(timeout|exited with code)"):
        evaluate_candidate_isolated(
            incumbent=incumbent,
            spec=time_capped,
            evolution_root=tmp_path / "timeout",
            seed=11,
            episodes_per_phase=20,
            eval_episodes=2,
        )
