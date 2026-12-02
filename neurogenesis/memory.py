"""Bounded, versioned episodic memory buffer with explicit eviction and migration."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from typing import Any

from neurogenesis.config.schema import MemoryConfig, ReplayPolicy, SplitName

CURRENT_MEMORY_SCHEMA_VERSION = 2
SUPPORTED_ENV_VERSION = "gridworld-v1"


@dataclass(frozen=True)
class MemoryRecord:
    """Single versioned training transition stored in bounded episodic memory."""

    task_id: str
    env_version: str
    split: SplitName
    seed: int
    step_index: int
    observation: tuple[float, ...]
    action: int
    reward: float
    next_observation: tuple[float, ...]
    terminated: bool
    checkpoint_ref: str = ""
    schema_version: int = CURRENT_MEMORY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CURRENT_MEMORY_SCHEMA_VERSION:
            raise ValueError(
                f"Expected MemoryRecord schema_version={CURRENT_MEMORY_SCHEMA_VERSION}, "
                f"got {self.schema_version}."
            )
        if self.split != "train":
            raise ValueError(
                f"Episodic memory accepts split='train' only; rejected split={self.split!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-compatible dictionary."""
        data = asdict(self)
        data["observation"] = list(self.observation)
        data["next_observation"] = list(self.next_observation)
        return data

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any],
        *,
        allow_migration: bool = False,
        fallback_index: int = 0,
    ) -> tuple[MemoryRecord, bool]:
        """Deserialize a record, explicitly rejecting or migrating legacy schema versions."""
        if "schema_version" not in raw:
            raise ValueError("Memory record missing required schema_version.")
        version = int(raw["schema_version"])
        migrated = False

        if version == CURRENT_MEMORY_SCHEMA_VERSION:
            data = raw
        elif version == 1:
            if not allow_migration:
                raise ValueError(
                    "Legacy schema_version=1 record rejected; pass allow_migration=True to migrate."
                )
            migrated = True
            data = {
                "schema_version": CURRENT_MEMORY_SCHEMA_VERSION,
                "task_id": str(raw.get("task_id", "default")),
                "env_version": str(raw.get("env_version", SUPPORTED_ENV_VERSION)),
                "split": raw.get("split", "train"),
                "seed": int(raw.get("seed", 0)),
                "step_index": int(raw.get("step_index", fallback_index)),
                "observation": raw.get("observation", raw.get("obs")),
                "action": raw["action"],
                "reward": raw["reward"],
                "next_observation": raw.get("next_observation", raw.get("next_obs")),
                "terminated": raw.get("terminated", raw.get("done", False)),
                "checkpoint_ref": str(raw.get("checkpoint_ref", "")),
            }
        else:
            raise ValueError(f"Unsupported memory record schema_version: {version}")

        obs_raw = data.get("observation")
        next_obs_raw = data.get("next_observation")
        if not isinstance(obs_raw, (list, tuple)) or not isinstance(next_obs_raw, (list, tuple)):
            raise ValueError("Memory record observation and next_observation must be sequences.")

        record = cls(
            schema_version=CURRENT_MEMORY_SCHEMA_VERSION,
            task_id=str(data["task_id"]),
            env_version=str(data["env_version"]),
            split=data["split"],
            seed=int(data["seed"]),
            step_index=int(data["step_index"]),
            observation=tuple(float(v) for v in obs_raw),
            action=int(data["action"]),
            reward=float(data["reward"]),
            next_observation=tuple(float(v) for v in next_obs_raw),
            terminated=bool(data["terminated"]),
            checkpoint_ref=str(data.get("checkpoint_ref", "")),
        )
        return record, migrated


def disabled_memory_stats() -> dict[str, Any]:
    """Return zeroed memory diagnostics when episodic memory is disabled."""
    return {
        "enabled": False,
        "schema_version": CURRENT_MEMORY_SCHEMA_VERSION,
        "capacity": 0,
        "count": 0,
        "total_seen": 0,
        "evicted_count": 0,
        "eviction_policy": None,
        "replay_policy": None,
        "replay_steps_per_env_step": 0,
        "total_replay_steps": 0,
        "replay_ratio": 0.0,
        "bytes_stored": 0,
        "migrated_count": 0,
        "per_task_counts": {},
    }


class EpisodicMemory:
    """Bounded episodic transition buffer with explicit FIFO, reservoir, or per-task FIFO eviction.

    Eviction policies:
    - ``fifo``: appends while ``len(records) < capacity``; once full, evicts the oldest
      inserted record (index 0) and appends the newest record at the tail.
    - ``reservoir``: Vitter Algorithm R using a dedicated deterministic PRNG so each of
      ``total_seen`` inserted records has uniform inclusion probability ``capacity / total_seen``.
    - ``per_task_fifo``: dynamically caps each seen ``task_id`` at ``capacity // len(seen_tasks)``
      (distributing remainder across sorted seen tasks without future task knowledge) and evicts
      the oldest records first within over-quota task buckets.
    """

    def __init__(self, config: MemoryConfig | None = None, *, seed: int = 0) -> None:
        self.config = config or MemoryConfig()
        self.seed = seed
        self._rng = random.Random(seed)
        self._records: list[MemoryRecord] = []
        self._total_seen = 0
        self._evicted_count = 0
        self._migrated_count = 0

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> tuple[MemoryRecord, ...]:
        """Read-only snapshot of stored records in buffer order."""
        return tuple(self._records)

    def per_task_counts(self) -> dict[str, int]:
        """Return sorted mapping of currently stored record counts per task_id."""
        counts: dict[str, int] = {}
        for rec in self._records:
            counts[rec.task_id] = counts.get(rec.task_id, 0) + 1
        return {task_id: counts[task_id] for task_id in sorted(counts)}

    def append(self, record: MemoryRecord) -> None:
        """Insert a training transition while strictly enforcing capacity and split isolation."""
        if record.split != "train":
            raise ValueError(
                f"EpisodicMemory accepts split='train' only; rejected split={record.split!r}."
            )
        self._total_seen += 1
        if self.config.eviction_policy == "per_task_fifo":
            # ponytail: O(capacity) scan per append (~0.05s at cap=450); use deques if scaled.
            self._records.append(record)
            counts: dict[str, int] = {}
            for rec in self._records:
                counts[rec.task_id] = counts.get(rec.task_id, 0) + 1
            seen_tasks = sorted(counts)
            base_quota, remainder = divmod(self.config.capacity, len(seen_tasks))
            quotas = {
                task_id: base_quota + (1 if idx < remainder else 0)
                for idx, task_id in enumerate(seen_tasks)
            }
            excess = {
                task_id: counts[task_id] - quotas[task_id]
                for task_id in seen_tasks
                if counts[task_id] > quotas[task_id]
            }
            if excess:
                kept: list[MemoryRecord] = []
                removed = 0
                for rec in self._records:
                    drop = excess.get(rec.task_id, 0)
                    if drop > 0:
                        excess[rec.task_id] = drop - 1
                        removed += 1
                    else:
                        kept.append(rec)
                self._records = kept
                self._evicted_count += removed
            return

        if len(self._records) < self.config.capacity:
            self._records.append(record)
            return

        self._evicted_count += 1
        if self.config.eviction_policy == "fifo":
            self._records.pop(0)
            self._records.append(record)
        else:
            slot = self._rng.randrange(self._total_seen)
            if slot < self.config.capacity:
                self._records[slot] = record

    def to_dict(self) -> dict[str, Any]:
        """Serialize full memory state under CURRENT_MEMORY_SCHEMA_VERSION."""
        return {
            "schema_version": CURRENT_MEMORY_SCHEMA_VERSION,
            "capacity": self.config.capacity,
            "eviction_policy": self.config.eviction_policy,
            "total_seen": self._total_seen,
            "evicted_count": self._evicted_count,
            "migrated_count": self._migrated_count,
            "records": [record.to_dict() for record in self._records],
        }

    def bytes_stored(self) -> int:
        """Deterministic canonical UTF-8 JSON byte footprint of stored memory state."""
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return len(encoded)

    def stats(self) -> dict[str, Any]:
        """Return bounded memory capacity, eviction, schema, and byte-footprint metrics."""
        return {
            "enabled": True,
            "schema_version": CURRENT_MEMORY_SCHEMA_VERSION,
            "capacity": self.config.capacity,
            "count": len(self._records),
            "total_seen": self._total_seen,
            "evicted_count": self._evicted_count,
            "eviction_policy": self.config.eviction_policy,
            "replay_policy": self.config.replay_policy,
            "replay_steps_per_env_step": self.config.replay_steps,
            "total_replay_steps": 0,
            "replay_ratio": 0.0,
            "bytes_stored": self.bytes_stored(),
            "migrated_count": self._migrated_count,
            "per_task_counts": self.per_task_counts(),
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        seed: int = 0,
        allow_migration: bool = False,
    ) -> EpisodicMemory:
        """Deserialize bounded memory state, rejecting or explicitly migrating old schemas."""
        if "schema_version" not in payload:
            raise ValueError("Memory payload missing required schema_version.")
        version = int(payload["schema_version"])
        if version != CURRENT_MEMORY_SCHEMA_VERSION and not (allow_migration and version == 1):
            raise ValueError(f"Unsupported or disallowed memory payload schema_version={version}.")

        capacity = int(payload["capacity"])
        policy = str(payload.get("eviction_policy", "fifo"))
        if policy not in ("fifo", "reservoir", "per_task_fifo"):
            raise ValueError(f"Unsupported eviction_policy in memory payload: {policy!r}")
        raw_records = payload.get("records", [])
        if not isinstance(raw_records, list):
            raise ValueError("Memory payload records must be a list.")
        if len(raw_records) > capacity:
            raise ValueError(
                f"Serialized record count ({len(raw_records)}) exceeds capacity ({capacity})."
            )

        mem = cls(
            MemoryConfig(
                capacity=capacity,
                eviction_policy=policy,  # type: ignore[arg-type]
            ),
            seed=seed,
        )
        migrated_total = int(payload.get("migrated_count", 0))
        loaded_records: list[MemoryRecord] = []
        for idx, raw_rec in enumerate(raw_records):
            if not isinstance(raw_rec, dict):
                raise ValueError("Each serialized memory record must be a dictionary.")
            rec, was_migrated = MemoryRecord.from_dict(
                raw_rec, allow_migration=allow_migration, fallback_index=idx
            )
            if was_migrated:
                migrated_total += 1
            loaded_records.append(rec)

        mem._records = loaded_records
        mem._total_seen = int(payload.get("total_seen", len(loaded_records)))
        mem._evicted_count = int(payload.get("evicted_count", 0))
        mem._migrated_count = migrated_total
        return mem


class ReplaySampler:
    """Deterministic replay sampler enforcing training-split isolation.

    Sampling policies:
    - ``uniform``: uniform sampling with replacement across stored training transitions.
    - ``task_balanced``: draws a ``task_id`` uniformly from present tasks (sorted deterministically)
      and then samples one training transition uniformly from that task's subset.
    """

    def __init__(self, policy: ReplayPolicy = "uniform", *, seed: int = 0) -> None:
        if policy not in ("uniform", "task_balanced"):
            raise ValueError(f"Unsupported replay policy: {policy!r}")
        self.policy = policy
        self.seed = seed
        self._rng = random.Random(seed)

    def sample(self, memory: EpisodicMemory, batch_size: int) -> list[MemoryRecord]:
        """Draw `batch_size` training records deterministically; reject non-train records."""
        if batch_size < 0:
            raise ValueError("batch_size must be >= 0.")
        records = memory.records
        if not records or batch_size == 0:
            return []
        for rec in records:
            if rec.split != "train":
                raise ValueError(
                    f"Replay split-isolation violation: encountered split={rec.split!r}."
                )

        if self.policy == "uniform":
            return [records[self._rng.randrange(len(records))] for _ in range(batch_size)]

        buckets: dict[str, list[MemoryRecord]] = {}
        for rec in records:
            buckets.setdefault(rec.task_id, []).append(rec)
        task_ids = sorted(buckets)
        sampled: list[MemoryRecord] = []
        for _ in range(batch_size):
            task = task_ids[self._rng.randrange(len(task_ids))]
            task_records = buckets[task]
            sampled.append(task_records[self._rng.randrange(len(task_records))])
        return sampled
