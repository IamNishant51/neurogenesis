"""Integration and scientific-stability tests for SNN diagnostics artifacts (T012)."""

from __future__ import annotations

import json
from pathlib import Path

from neurogenesis.config import ExperimentConfig, LearnerConfig, SNNConfig
from neurogenesis.experiments import DIAGNOSTICS_SCHEMA_VERSION, file_sha256, run_experiment


def test_snn_diagnostics_written_to_bundle_and_repeatable(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="EXP-SNN-DIAG",
        seed=77,
        split="train",
        episodes=6,
        output_dir=str(tmp_path),
        learner=LearnerConfig(
            kind="snn_surrogate",
            learning_rate=0.01,
            snn=SNNConfig(hidden_size=16, num_steps=6, dt_ms=1.0),
        ),
    )
    run_a = run_experiment(cfg, run_id="diag-a")
    run_b = run_experiment(cfg, run_id="diag-b")

    assert run_a.spike_train_digest is not None
    assert run_a.spike_train_digest == run_b.spike_train_digest
    assert run_a.transition_digest == run_b.transition_digest
    assert run_a.mean_return == run_b.mean_return

    diag_path_a = run_a.artifact_dir / "neural_diagnostics.json"
    diag_path_b = run_b.artifact_dir / "neural_diagnostics.json"
    csv_path_a = run_a.artifact_dir / "neural_diagnostics_per_episode.csv"
    csv_path_b = run_b.artifact_dir / "neural_diagnostics_per_episode.csv"
    assert diag_path_a.is_file()
    assert csv_path_a.is_file()
    assert csv_path_a.read_text(encoding="utf-8") == csv_path_b.read_text(encoding="utf-8")

    diag_a = json.loads(diag_path_a.read_text(encoding="utf-8"))
    diag_b = json.loads(diag_path_b.read_text(encoding="utf-8"))
    assert diag_a["schema_version"] == DIAGNOSTICS_SCHEMA_VERSION
    assert diag_a["units"]["membrane_potential"] == "mV"
    assert len(diag_a["activity_summary"]["per_unit_firing_rate_hz"]) == 16
    assert diag_a["activity_summary"] == diag_b["activity_summary"]
    assert diag_a["membrane_mv"] == diag_b["membrane_mv"]
    assert diag_a["weights"] == diag_b["weights"]
    assert diag_a["stability"]["all_values_finite"] is True

    checksums = dict(
        line.split("  ", maxsplit=1)[::-1]
        for line in (run_a.artifact_dir / "checksums.sha256")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert "neural_diagnostics.json" in checksums
    assert "neural_diagnostics_per_episode.csv" in checksums
    assert file_sha256(diag_path_a) == checksums["neural_diagnostics.json"]
    assert file_sha256(csv_path_a) == checksums["neural_diagnostics_per_episode.csv"]


def test_snn_diagnostics_detects_silent_and_saturated_regimes(tmp_path: Path) -> None:
    silent_cfg = ExperimentConfig(
        experiment_id="EXP-SNN-SILENT",
        seed=5,
        episodes=2,
        output_dir=str(tmp_path),
        learner=LearnerConfig(
            kind="snn_fixed",
            snn=SNNConfig(hidden_size=8, num_steps=4, v_th_mv=500.0),
        ),
    )
    silent_run = run_experiment(silent_cfg, run_id="silent")
    silent_diag = json.loads(
        (silent_run.artifact_dir / "neural_diagnostics.json").read_text(encoding="utf-8")
    )
    assert silent_diag["activity_summary"]["total_spikes"] == 0
    assert silent_diag["activity_summary"]["silent_unit_fraction"] == 1.0
    assert silent_diag["stability"]["has_silent_units"] is True
    assert silent_diag["stability"]["exploding_activity"] is False

    saturated_cfg = ExperimentConfig(
        experiment_id="EXP-SNN-SAT",
        seed=5,
        episodes=2,
        output_dir=str(tmp_path),
        learner=LearnerConfig(
            kind="snn_fixed",
            snn=SNNConfig(
                hidden_size=8,
                num_steps=4,
                v_th_mv=-69.99,
                refractory_ms=0.0,
                input_scale_na=100.0,
            ),
        ),
    )
    sat_run = run_experiment(saturated_cfg, run_id="saturated")
    sat_diag = json.loads(
        (sat_run.artifact_dir / "neural_diagnostics.json").read_text(encoding="utf-8")
    )
    assert sat_diag["activity_summary"]["saturated_unit_fraction"] > 0.5
    assert sat_diag["stability"]["has_saturated_units"] is True
    assert sat_diag["stability"]["exploding_activity"] is True
