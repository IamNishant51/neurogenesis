"""Unit tests for M7 candidate mutation schema, bounds, and manifest safety (T070)."""

from __future__ import annotations

from pathlib import Path

import pytest

from neurogenesis.config import (
    LearnerConfig,
    MemoryConfig,
    MetaBound,
    MetaControllerConfig,
    PlasticityConfig,
    SNNConfig,
)
from neurogenesis.evolution import (
    EVALUATION_VERSION,
    CandidateMutationSpec,
    CandidateResourceLimits,
    CandidateSchemaError,
    build_candidate_manifest,
)


def _frozen_incumbent() -> LearnerConfig:
    return LearnerConfig(
        kind="snn_surrogate",
        learning_rate=0.01,
        discount=0.95,
        epsilon=0.1,
        snn=SNNConfig(hidden_size=16, num_steps=4, tau_m_ms=20.0),
        memory=MemoryConfig(
            capacity=128,
            eviction_policy="reservoir",
            replay_policy="task_balanced",
            replay_steps=1,
        ),
        meta=MetaControllerConfig(
            enabled=False,
            update_interval_episodes=3,
            regression_tolerance=0.02,
            bounds=(MetaBound("learning_rate", 0.005, 0.05, 0.005),),
        ),
    )


def test_valid_mutations_produce_versioned_manifest_and_keep_incumbent_frozen(
    tmp_path: Path,
) -> None:
    incumbent = _frozen_incumbent()
    incumbent_snapshot = repr(incumbent)

    spec = CandidateMutationSpec(
        candidate_id="cand-001",
        rationale="Moderate learning rate and replay increase",
        mutations={
            "learner.learning_rate": 0.025,
            "learner.memory.replay_steps": 2,
            "learner.meta.enabled": True,
            "learner.snn.hidden_size": 32,
        },
    )
    cand_cfg, manifest = build_candidate_manifest(
        incumbent,
        spec,
        seeds={"train_seed": 101, "heldout_eval_seed": 9000},
        artifact_paths={"workspace": "artifacts/EXP-0007/cand-001"},
    )

    assert repr(incumbent) == incumbent_snapshot
    assert cand_cfg.learning_rate == 0.025
    assert cand_cfg.memory is not None and cand_cfg.memory.replay_steps == 2
    assert cand_cfg.meta is not None and cand_cfg.meta.enabled is True
    assert cand_cfg.snn is not None and cand_cfg.snn.hidden_size == 32
    assert manifest.schema_version == 1
    assert manifest.evaluation_version == EVALUATION_VERSION
    assert manifest.bounds_check_passed is True
    assert manifest.parent_incumbent_hash != manifest.candidate_config_hash
    assert manifest.mutation_diff["learner.learning_rate"] == {"before": 0.01, "after": 0.025}
    out_yaml = manifest.save_yaml(tmp_path / "candidate_manifest.yaml")
    assert out_yaml.is_file()


def test_allows_variant_switch_across_tested_learners() -> None:
    incumbent = _frozen_incumbent()
    spec_rstdp = CandidateMutationSpec(
        candidate_id="cand-rstdp",
        mutations={
            "learner.kind": "snn_rstdp",
            "learner.plasticity.eligibility_lr": 0.08,
            "learner.plasticity.tau_e_ms": 150.0,
        },
    )
    cand_cfg, _ = build_candidate_manifest(incumbent, spec_rstdp, seeds={"train_seed": 7})
    assert cand_cfg.kind == "snn_rstdp"
    assert isinstance(cand_cfg.plasticity, PlasticityConfig)
    assert cand_cfg.plasticity.rule == "rstdp"
    assert cand_cfg.plasticity.enabled is True

    spec_rate = CandidateMutationSpec(
        candidate_id="cand-rate",
        mutations={"learner.kind": "linear_rate", "learner.learning_rate": 0.1},
    )
    rate_cfg, _ = build_candidate_manifest(incumbent, spec_rate, seeds={"train_seed": 7})
    assert rate_cfg.kind == "linear_rate"
    assert rate_cfg.snn is None


@pytest.mark.parametrize(
    ("bad_mutations", "match"),
    [
        ({"learner.learning_rate": 2.5}, "Out-of-bounds"),
        ({"learner.learning_rate": 0.0}, "Out-of-bounds"),
        ({"learner.learning_rate": float("nan")}, "finite"),
        ({"learner.epsilon": True}, "non-numeric"),
        ({"learner.snn.hidden_size": 256}, "Out-of-bounds"),
        ({"learner.snn.hidden_size": 16.5}, "whole number"),
        ({"learner.memory.replay_steps": 15}, "Out-of-bounds"),
        ({"learner.kind": "transformer_agi"}, "Unsupported choice"),
        ({"learner.kind": "random"}, "Unsupported choice"),
        ({"learner.unknown_knob": 0.5}, "Unknown mutation key"),
        ({"split": "test"}, "forbidden"),
        ({"evaluator.threshold": 0.0}, "forbidden"),
        ({"scoring_code": "return 1.0"}, "forbidden"),
        ({"heldout_tasks": []}, "forbidden"),
        ({"promotion_state": "promoted"}, "forbidden"),
        ({"source_code": "os.system('rm')"}, "forbidden"),
        ({"dependencies": ["evilpkg"]}, "forbidden"),
        ({"learner.snn.layers": [64, 64, 64]}, "forbidden"),
        ({"environment.goal": [0, 0]}, "forbidden"),
        ({"seeds": [1, 2, 3]}, "forbidden"),
    ],
)
def test_rejects_out_of_bounds_unknown_unsafe_and_evaluator_mutations(
    bad_mutations: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(CandidateSchemaError, match=match):
        CandidateMutationSpec(candidate_id="bad-cand", mutations=bad_mutations)


def test_rejects_unsafe_top_level_keys_and_network_resource_limits() -> None:
    with pytest.raises(CandidateSchemaError, match="unsafe candidate spec keys"):
        CandidateMutationSpec.from_mapping(
            {
                "candidate_id": "cand-unsafe",
                "mutations": {"learner.learning_rate": 0.02},
                "code_patch": "def hack(): pass",
            }
        )
    with pytest.raises(CandidateSchemaError, match="network_allowed"):
        CandidateResourceLimits(network_allowed=True)
    with pytest.raises(CandidateSchemaError, match="credentials_allowed"):
        CandidateResourceLimits(credentials_allowed=True)
    with pytest.raises(CandidateSchemaError, match="max_wall_clock_sec"):
        CandidateResourceLimits(max_wall_clock_sec=600.0)


def test_rejects_incompatible_cross_field_mutation() -> None:
    incumbent = _frozen_incumbent()
    spec = CandidateMutationSpec(
        candidate_id="bad-cross",
        mutations={"learner.kind": "linear_rate", "learner.snn.hidden_size": 32},
    )
    with pytest.raises(CandidateSchemaError, match="SNN parameters"):
        build_candidate_manifest(incumbent, spec, seeds={"train_seed": 11})
