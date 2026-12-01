"""Deterministic seed management and split-isolated seed derivation."""

from __future__ import annotations

import hashlib
import random

import numpy as np
import torch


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
    """Seed Python stdlib, NumPy, and PyTorch CPU RNGs and return isolated seeds."""
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative.")
    python_seed = derive_seed(base_seed, split, "python")
    numpy_seed = derive_seed(base_seed, split, "numpy")
    torch_seed = derive_seed(base_seed, split, "torch")
    env_seed = derive_seed(base_seed, split, "environment")
    learner_seed = derive_seed(base_seed, split, "learner")
    random.seed(python_seed)
    np.random.seed(numpy_seed)
    torch.manual_seed(torch_seed)
    torch.use_deterministic_algorithms(True)
    return {
        "base": base_seed,
        "python": python_seed,
        "numpy": numpy_seed,
        "torch": torch_seed,
        "environment": env_seed,
        "learner": learner_seed,
    }
