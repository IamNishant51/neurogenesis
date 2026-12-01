"""Deterministic seed management and split-isolated seed derivation."""

from __future__ import annotations

import hashlib
import random


def derive_seed(base_seed: int, split: str, component: str) -> int:
    """Derive a deterministic 32-bit unsigned seed isolated by split and component."""
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative.")
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unsupported split namespace: {split!r}")
    if not component:
        raise ValueError("component must be non-empty.")
    payload = f"neurogenesis-v1:{base_seed}:{split}:{component}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big")


def set_global_seeds(base_seed: int, split: str = "train") -> dict[str, int]:
    """Seed Python stdlib RNG and return split-isolated component seeds."""
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative.")
    python_seed = derive_seed(base_seed, split, "python")
    env_seed = derive_seed(base_seed, split, "environment")
    learner_seed = derive_seed(base_seed, split, "learner")
    random.seed(python_seed)
    return {
        "base": base_seed,
        "python": python_seed,
        "environment": env_seed,
        "learner": learner_seed,
    }
