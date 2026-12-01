"""Thin CLI entry point for deterministic M0 smoke experiments."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from neurogenesis.config.load import load_config
from neurogenesis.experiments.runner import run_experiment


def main(argv: Sequence[str] | None = None) -> int:
    """Run a configured deterministic experiment and print its summary JSON."""
    parser = argparse.ArgumentParser(description="Run a NeuroGenesis M0 smoke experiment.")
    parser.add_argument(
        "--config",
        default="configs/experiments/smoke.yaml",
        help="Path to experiment YAML/JSON configuration.",
    )
    parser.add_argument("--run-id", default=None, help="Optional explicit run identifier.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional override for artifact output directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for base seed.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.output_dir is not None:
        cfg = replace(cfg, output_dir=args.output_dir)
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)

    summary = run_experiment(cfg, run_id=args.run_id, repo_root=Path.cwd())
    payload: dict[str, object] = {
        "run_id": summary.run_id,
        "experiment_id": summary.experiment_id,
        "artifact_dir": str(summary.artifact_dir),
        "config_hash": summary.config_hash,
        "seed": summary.seed,
        "git_commit": summary.git_commit,
        "episodes": summary.episodes,
        "mean_return": summary.mean_return,
        "completion_rate": summary.completion_rate,
        "mean_steps": summary.mean_steps,
        "transition_digest": summary.transition_digest,
    }
    if summary.spike_train_digest is not None:
        payload["spike_train_digest"] = summary.spike_train_digest
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
