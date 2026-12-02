"""Unit tests for bounded episodic memory schema versioning, eviction, and runner stats (T040)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from neurogenesis.config import ExperimentConfig, LearnerConfig, MemoryConfig, load_config
from neurogenesis.experiments import run_experiment
from neurogenesis.memory import (
    CURRENT_MEMORY_SCHEMA_VERSION,
    SUPPORTED_ENV_VERSION,
    EpisodicMemory,
    MemoryRecord,
)


def _make_record(step_index: int, *, task_id: str = "task-a", split: str = "train") -> MemoryRecord:
    return MemoryRecord(
        task_id=task_id,
        env_version=SUPPORTED_ENV_VERSION,
        split=split,  # type: ignore[arg-type]
        seed=7,
        step_index=step_index,
        observation=(float(step_index), 0.0, 0.0, 0.0, 0.0, 0.0),
        action=step_index % 4,
        reward=-0.02,
        next_observation=(float(step_index + 1), 0.0, 0.0, 0.0, 0.0, 0.0),
        terminated=False,
        checkpoint_ref=f"episode:{step_index // 10}",
    )


def test_bounded_capacity_fifo_and_reservoir_eviction() -> None:
    fifo = EpisodicMemory(MemoryConfig(capacity=5, eviction_policy="fifo"), seed=42)
    reservoir_a = EpisodicMemory(MemoryConfig(capacity=5, eviction_policy="reservoir"), seed=42)
    reservoir_b = EpisodicMemory(MemoryConfig(capacity=5, eviction_policy="reservoir"), seed=42)

    for step in range(25):
        rec = _make_record(step)
        fifo.append(rec)
        reservoir_a.append(rec)
        reservoir_b.append(rec)
        assert len(fifo) <= 5
        assert len(reservoir_a) <= 5

    assert [r.step_index for r in fifo.records] == [20, 21, 22, 23, 24]
    assert fifo.stats()["evicted_count"] == 20
    assert fifo.stats()["total_seen"] == 25
    assert [r.step_index for r in reservoir_a.records] == [
        r.step_index for r in reservoir_b.records
    ]
    assert reservoir_a.stats()["evicted_count"] == 20
    assert reservoir_a.bytes_stored() > 0


def test_memory_rejects_non_train_splits() -> None:
    mem = EpisodicMemory(MemoryConfig(capacity=4, eviction_policy="fifo"))
    for split in ("val", "test"):
        with pytest.raises(ValueError, match="split='train'"):
            _make_record(0, split=split)
        valid_rec = _make_record(0, split="train")
        object.__setattr__(valid_rec, "split", split)
        with pytest.raises(ValueError, match="split='train'"):
            mem.append(valid_rec)


def test_schema_version_rejection_and_explicit_migration() -> None:
    mem = EpisodicMemory(MemoryConfig(capacity=4, eviction_policy="fifo"))
    mem.append(_make_record(0))
    mem.append(_make_record(1))
    payload = mem.to_dict()
    assert payload["schema_version"] == CURRENT_MEMORY_SCHEMA_VERSION

    restored = EpisodicMemory.from_dict(payload)
    assert restored.to_dict() == payload
    assert restored.bytes_stored() == mem.bytes_stored()

    legacy_v1: dict[str, Any] = {
        "schema_version": 1,
        "capacity": 4,
        "eviction_policy": "fifo",
        "records": [
            {
                "schema_version": 1,
                "obs": [0.1, 0.2],
                "action": 1,
                "reward": 0.5,
                "next_obs": [0.3, 0.4],
                "done": True,
            }
        ],
    }
    with pytest.raises(ValueError, match="schema_version=1"):
        EpisodicMemory.from_dict(legacy_v1, allow_migration=False)

    migrated = EpisodicMemory.from_dict(legacy_v1, allow_migration=True)
    assert len(migrated) == 1
    assert migrated.stats()["migrated_count"] == 1
    assert migrated.records[0].schema_version == CURRENT_MEMORY_SCHEMA_VERSION
    assert migrated.records[0].terminated is True
    assert migrated.records[0].split == "train"

    unknown_v99 = dict(payload, schema_version=99)
    with pytest.raises(ValueError, match="schema_version=99"):
        EpisodicMemory.from_dict(unknown_v99, allow_migration=True)


def test_runner_and_yaml_report_bounded_memory_usage(tmp_path: Path) -> None:
    cfg_path = tmp_path / "mem.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "experiment_id: EXP-MEM-TEST",
                "seed: 7",
                "split: train",
                "episodes: 4",
                f"output_dir: {tmp_path.as_posix()}",
                "learner:",
                "  kind: tabular_q",
                "  memory:",
                "    capacity: 25",
                "    eviction_policy: fifo",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_path)
    assert loaded.learner.memory == MemoryConfig(capacity=25, eviction_policy="fifo")

    summary = run_experiment(loaded, run_id="mem-run")
    metrics = json.loads((summary.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    mem_stats = metrics["memory_stats"]
    assert mem_stats["enabled"] is True
    assert mem_stats["schema_version"] == CURRENT_MEMORY_SCHEMA_VERSION
    assert mem_stats["capacity"] == 25
    assert mem_stats["count"] <= 25
    assert mem_stats["bytes_stored"] == summary.memory_bytes_stored > 0

    no_mem_summary = run_experiment(
        ExperimentConfig(
            experiment_id="EXP-NOMEM-TEST",
            seed=7,
            episodes=2,
            output_dir=str(tmp_path),
            learner=LearnerConfig(kind="tabular_q"),
        ),
        run_id="nomem-run",
    )
    no_mem_metrics = json.loads(
        (no_mem_summary.artifact_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert no_mem_metrics["memory_stats"]["enabled"] is False
    assert no_mem_metrics["memory_stats"]["bytes_stored"] == 0


def test_per_task_fifo_dynamic_quota_eviction_and_serialization() -> None:
    mem_a = EpisodicMemory(MemoryConfig(capacity=12, eviction_policy="per_task_fifo"), seed=101)
    mem_prefix_only = EpisodicMemory(
        MemoryConfig(capacity=12, eviction_policy="per_task_fifo"), seed=101
    )

    # Phase 1: 1 seen task -> keeps newest 12 records for task-0 (steps 3..14)
    for step in range(15):
        rec = _make_record(step, task_id="task-0")
        mem_a.append(rec)
        mem_prefix_only.append(rec)
        assert len(mem_a) <= 12

    # Zero future-task leakage: identical Phase 1 trace before seeing later tasks
    assert mem_a.to_dict() == mem_prefix_only.to_dict()
    assert mem_a.stats()["per_task_counts"] == {"task-0": 12}
    assert [r.step_index for r in mem_a.records] == list(range(3, 15))

    # Phase 2: 2 seen tasks -> cap becomes 12 // 2 = 6 per task, oldest evicted first
    for step in range(8):
        mem_a.append(_make_record(100 + step, task_id="task-1"))
        assert len(mem_a) <= 12
    assert mem_a.stats()["per_task_counts"] == {"task-0": 6, "task-1": 6}
    assert [r.step_index for r in mem_a.records if r.task_id == "task-0"] == list(range(9, 15))
    assert [r.step_index for r in mem_a.records if r.task_id == "task-1"] == list(range(102, 108))

    # Phase 3: 3 seen tasks -> cap becomes 12 // 3 = 4 per task
    for step in range(6):
        mem_a.append(_make_record(200 + step, task_id="task-2"))
        assert len(mem_a) <= 12
    stats = mem_a.stats()
    assert stats["per_task_counts"] == {"task-0": 4, "task-1": 4, "task-2": 4}
    assert stats["count"] + stats["evicted_count"] == stats["total_seen"] == 29
    assert [r.step_index for r in mem_a.records if r.task_id == "task-0"] == [11, 12, 13, 14]
    assert [r.step_index for r in mem_a.records if r.task_id == "task-1"] == [104, 105, 106, 107]
    assert [r.step_index for r in mem_a.records if r.task_id == "task-2"] == [202, 203, 204, 205]

    # Deterministic round-trip serialization + split isolation
    payload = mem_a.to_dict()
    assert payload["eviction_policy"] == "per_task_fifo"
    restored = EpisodicMemory.from_dict(payload, seed=101)
    assert restored.to_dict() == payload
    assert restored.bytes_stored() == mem_a.bytes_stored()
    assert restored.stats()["per_task_counts"] == stats["per_task_counts"]

    bad_rec = _make_record(999, task_id="task-2", split="train")
    object.__setattr__(bad_rec, "split", "test")
    with pytest.raises(ValueError, match="split='train'"):
        mem_a.append(bad_rec)


def test_per_task_fifo_non_divisible_capacity_and_legacy_hash_stability() -> None:
    mem = EpisodicMemory(MemoryConfig(capacity=7, eviction_policy="per_task_fifo"))
    for step in range(5):
        mem.append(_make_record(step, task_id="task-a"))
    for step in range(5):
        mem.append(_make_record(10 + step, task_id="task-b"))
    for step in range(5):
        mem.append(_make_record(20 + step, task_id="task-c"))
    assert len(mem) == 7
    assert sum(mem.stats()["per_task_counts"].values()) == 7
    assert max(mem.stats()["per_task_counts"].values()) <= 7 // 3 + 1

    # Unchanged config hash for fifo/reservoir when per_task_fifo is not selected
    cfg_fifo = ExperimentConfig(
        experiment_id="HASH-CHECK",
        seed=42,
        learner=LearnerConfig(
            kind="tabular_q",
            memory=MemoryConfig(
                capacity=450, eviction_policy="fifo", replay_policy="task_balanced"
            ),
        ),
    )
    cfg_res = ExperimentConfig(
        experiment_id="HASH-CHECK",
        seed=42,
        learner=LearnerConfig(
            kind="tabular_q",
            memory=MemoryConfig(
                capacity=450, eviction_policy="reservoir", replay_policy="task_balanced"
            ),
        ),
    )
    assert cfg_fifo.config_hash() != cfg_res.config_hash()
    assert (
        cfg_fifo.config_hash() == "58eb1eebbf16fcf94a772f511523a2873ec06d18c4dd131dbf64356462b34a17"
    )
    assert MemoryConfig().eviction_policy == "fifo"
