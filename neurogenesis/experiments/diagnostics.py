"""Structured SNN spike, membrane, population activity, and weight diagnostics (T012).

Documented schema (`neural_diagnostics.json`, `schema_version = 1`):
    schema_version: int (= 1)
    experiment_id: str
    run_id: str
    seed: int
    split: str
    learner: str
    units: {"membrane_potential": "mV", "dt": "ms", "firing_rate": "Hz", "weight_norm": "L2"}
    spike_train_digest: str (SHA-256 hex digest over per-step uint8 spike tensors)
    activity_summary: {total_env_steps, total_snn_ticks, total_spikes, mean_firing_rate_hz,
        spike_sparsity, per_unit_firing_rate_hz, silent_unit_fraction, saturated_unit_fraction}
    membrane_mv: {mean, std, min, max}
    weights: {initial, final, mean_update_norm, update_frequency}
    stability: {has_silent_units, has_saturated_units, exploding_activity, all_values_finite}

Episode CSV schema (`neural_diagnostics_per_episode.csv`):
    episode, steps, spike_count, mean_firing_rate_hz, spike_sparsity,
    silent_unit_fraction, saturated_unit_fraction, membrane_mean_mv, membrane_std_mv,
    membrane_min_mv, membrane_max_mv, mean_update_norm, update_frequency, total_weight_l2_norm
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from neurogenesis.learners.snn import SNNQLearner

DIAGNOSTICS_SCHEMA_VERSION = 1

EPISODE_DIAGNOSTICS_FIELDS: tuple[str, ...] = (
    "episode",
    "steps",
    "spike_count",
    "mean_firing_rate_hz",
    "spike_sparsity",
    "silent_unit_fraction",
    "saturated_unit_fraction",
    "membrane_mean_mv",
    "membrane_std_mv",
    "membrane_min_mv",
    "membrane_max_mv",
    "mean_update_norm",
    "update_frequency",
    "total_weight_l2_norm",
)


class _RunningMoments:
    """Exact scalar running mean/variance/min/max over tensor entries."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_val = math.inf
        self.max_val = -math.inf
        self.all_finite = True

    def update(self, tensor: torch.Tensor) -> None:
        flat = tensor.detach().to(dtype=torch.float64).reshape(-1)
        if not bool(torch.isfinite(flat).all().item()):
            self.all_finite = False
        n = int(flat.numel())
        if n == 0:
            return
        batch_mean = float(flat.mean().item())
        batch_m2 = float(((flat - batch_mean) ** 2).sum().item())
        if self.count == 0:
            self.mean = batch_mean
            self.m2 = batch_m2
        else:
            delta = batch_mean - self.mean
            new_count = self.count + n
            self.mean += delta * (n / new_count)
            self.m2 += batch_m2 + delta * delta * (self.count * n / new_count)
        self.count += n
        self.min_val = min(self.min_val, float(flat.min().item()))
        self.max_val = max(self.max_val, float(flat.max().item()))

    def summary(self) -> dict[str, float]:
        if self.count == 0:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        return {
            "mean": round(self.mean, 6),
            "std": round((self.m2 / self.count) ** 0.5, 6),
            "min": round(self.min_val, 6),
            "max": round(self.max_val, 6),
        }


class SNNDiagnosticsRecorder:
    """Accumulates step-level SNN diagnostics and writes versioned run artifacts."""

    def __init__(self, learner: SNNQLearner) -> None:
        self.learner = learner
        self.hidden_size = learner.network.config.hidden_size
        self.dt_ms = learner.network.config.dt_ms
        self.initial_weights = learner.weight_diagnostics()
        self.spike_hasher = hashlib.sha256()

        self.run_steps = 0
        self.run_ticks = 0
        self.run_unit_spikes = torch.zeros(self.hidden_size, dtype=torch.float64)
        self.run_membrane = _RunningMoments()
        self.run_update_sum = 0.0
        self.run_update_count = 0

        self.episode_rows: list[dict[str, Any]] = []
        self._start_episode()

    def _start_episode(self) -> None:
        self._ep_steps = 0
        self._ep_ticks = 0
        self._ep_unit_spikes = torch.zeros(self.hidden_size, dtype=torch.float64)
        self._ep_membrane = _RunningMoments()
        self._ep_update_sum = 0.0
        self._ep_update_count = 0

    def record_step(self) -> None:
        """Record spikes, membrane potentials, and update magnitude from latest step."""
        trace = self.learner.last_step_trace()
        if trace is None:
            return
        spikes, membranes_mv, update_norm = trace
        ticks = int(spikes.shape[0])
        unit_spikes = spikes.detach().sum(dim=(0, 1)).to(dtype=torch.float64)

        self.spike_hasher.update(spikes.to(dtype=torch.uint8).contiguous().numpy().tobytes())

        self._ep_steps += 1
        self._ep_ticks += ticks
        self._ep_unit_spikes += unit_spikes
        self._ep_membrane.update(membranes_mv)
        self._ep_update_sum += update_norm
        if update_norm > 0.0:
            self._ep_update_count += 1

        self.run_steps += 1
        self.run_ticks += ticks
        self.run_unit_spikes += unit_spikes
        self.run_membrane.update(membranes_mv)
        self.run_update_sum += update_norm
        if update_norm > 0.0:
            self.run_update_count += 1

    def finish_episode(self, episode: int) -> None:
        """Finalize and store per-episode neural diagnostics row."""
        total_spikes = int(self._ep_unit_spikes.sum().item())
        total_unit_ticks = max(1, self._ep_ticks * self.hidden_size)
        duration_sec = max(1e-9, (self._ep_ticks * self.dt_ms) / 1000.0)
        mean_rate_hz = total_spikes / (self.hidden_size * duration_sec)
        sparsity = 1.0 - (total_spikes / total_unit_ticks)
        unit_duty = self._ep_unit_spikes / max(1, self._ep_ticks)
        silent_frac = float((unit_duty == 0.0).to(dtype=torch.float64).mean().item())
        saturated_frac = float((unit_duty >= 0.9).to(dtype=torch.float64).mean().item())
        mem = self._ep_membrane.summary()
        weights_now = self.learner.weight_diagnostics()

        self.episode_rows.append(
            {
                "episode": episode,
                "steps": self._ep_steps,
                "spike_count": total_spikes,
                "mean_firing_rate_hz": round(mean_rate_hz, 4),
                "spike_sparsity": round(sparsity, 6),
                "silent_unit_fraction": round(silent_frac, 6),
                "saturated_unit_fraction": round(saturated_frac, 6),
                "membrane_mean_mv": mem["mean"],
                "membrane_std_mv": mem["std"],
                "membrane_min_mv": mem["min"],
                "membrane_max_mv": mem["max"],
                "mean_update_norm": round(self._ep_update_sum / max(1, self._ep_steps), 6),
                "update_frequency": round(self._ep_update_count / max(1, self._ep_steps), 6),
                "total_weight_l2_norm": weights_now["total_l2_norm"],
            }
        )
        self._start_episode()

    def write_artifacts(
        self,
        artifact_dir: Path,
        *,
        experiment_id: str,
        run_id: str,
        seed: int,
        split: str,
        learner_kind: str,
    ) -> str:
        """Write JSON + CSV diagnostics into `artifact_dir` and return spike_train_digest."""
        digest = self.spike_hasher.hexdigest()
        total_spikes = int(self.run_unit_spikes.sum().item())
        total_unit_ticks = max(1, self.run_ticks * self.hidden_size)
        duration_sec = max(1e-9, (self.run_ticks * self.dt_ms) / 1000.0)
        per_unit_hz = [round(float(c.item()) / duration_sec, 4) for c in self.run_unit_spikes]
        unit_duty = self.run_unit_spikes / max(1, self.run_ticks)
        silent_frac = float((unit_duty == 0.0).to(dtype=torch.float64).mean().item())
        saturated_frac = float((unit_duty >= 0.9).to(dtype=torch.float64).mean().item())
        mean_rate_hz = total_spikes / (self.hidden_size * duration_sec)
        final_weights = self.learner.weight_diagnostics()

        payload: dict[str, Any] = {
            "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
            "experiment_id": experiment_id,
            "run_id": run_id,
            "seed": seed,
            "split": split,
            "learner": learner_kind,
            "units": {
                "membrane_potential": "mV",
                "dt": "ms",
                "firing_rate": "Hz",
                "weight_norm": "L2",
            },
            "spike_train_digest": digest,
            "activity_summary": {
                "total_env_steps": self.run_steps,
                "total_snn_ticks": self.run_ticks,
                "total_spikes": total_spikes,
                "mean_firing_rate_hz": round(mean_rate_hz, 4),
                "spike_sparsity": round(1.0 - (total_spikes / total_unit_ticks), 6),
                "per_unit_firing_rate_hz": per_unit_hz,
                "silent_unit_fraction": round(silent_frac, 6),
                "saturated_unit_fraction": round(saturated_frac, 6),
            },
            "membrane_mv": self.run_membrane.summary(),
            "weights": {
                "plasticity_rule": self.learner.plasticity_rule,
                "is_plastic": self.learner.is_plastic,
                "initial": self.initial_weights,
                "final": final_weights,
                "mean_update_norm": round(self.run_update_sum / max(1, self.run_steps), 6),
                "update_frequency": round(self.run_update_count / max(1, self.run_steps), 6),
            },
            "stability": {
                "has_silent_units": silent_frac > 0.0,
                "has_saturated_units": saturated_frac > 0.0,
                "exploding_activity": saturated_frac > 0.5,
                "all_values_finite": self.run_membrane.all_finite,
            },
        }
        (artifact_dir / "neural_diagnostics.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        with (artifact_dir / "neural_diagnostics_per_episode.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(EPISODE_DIAGNOSTICS_FIELDS))
            writer.writeheader()
            writer.writerows(self.episode_rows)
        return digest
